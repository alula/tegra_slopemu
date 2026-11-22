/*
 * Nintendo Switch BIS (eMMC) encryption block driver
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Presents a plaintext eMMC image to the guest as if its BIS partitions
 * were encrypted, so the image itself can be kept decrypted (and e.g. in
 * qcow2 format, or mounted on the host with qemu-nbd).  Guest reads of an
 * encrypted partition are encrypted on the fly, guest writes are decrypted
 * before reaching the child image.
 *
 * The child image layout is the one used by the eMMC model in hw/sd/sd.c:
 * BOOT0 || BOOT1 || USER, where USER starts at "user-offset" and holds a
 * GPT.  The GPT is unencrypted on real hardware and is parsed at open time
 * to locate the partitions.  BOOT0, BOOT1, the GPT and any partition not
 * listed in nxbis_partition_keys are passed through unchanged.
 *
 * BIS crypto is AES-128-XTS over 0x4000 byte units numbered from the start
 * of each partition, with the unit number stored big-endian in the tweak
 * (https://switchbrew.org/wiki/Flash_Filesystem).
 */

#include "qemu/osdep.h"
#include "block/block-io.h"
#include "block/block_int.h"
#include "crypto/cipher.h"
#include "crypto/secret_common.h"
#include "qapi/error.h"
#include "qemu/bswap.h"
#include "qemu/cutils.h"
#include "qemu/error-report.h"
#include "qemu/memalign.h"
#include "qemu/module.h"
#include "qemu/option.h"
#include "qemu/units.h"

#define NXBIS_UNIT_SIZE         0x4000
#define NXBIS_NUM_KEYS          4
#define NXBIS_KEY_SIZE          32
#define NXBIS_DEFAULT_USER_OFFSET (2 * 4 * MiB)

#define GPT_SIGNATURE           "EFI PART"
#define GPT_MAX_ENTRIES_SIZE    (128 * 128)
#define GPT_NAME_CHARS          36

static const struct {
    const char *name;
    int key;
} nxbis_partition_keys[] = {
    { "PRODINFO",  0 },
    { "PRODINFOF", 0 },
    { "SAFE",      1 },
    { "SYSTEM",    2 },
    { "USER",      3 },
};

typedef struct NxbisPartition {
    char name[GPT_NAME_CHARS + 1];
    uint64_t start; /* byte offsets in the child image */
    uint64_t end;
    QCryptoCipher *cipher; /* NULL for passthrough partitions */
} NxbisPartition;

typedef struct BDRVNxbisState {
    QCryptoCipher *ciphers[NXBIS_NUM_KEYS];
    NxbisPartition *parts; /* sorted by start offset */
    int nb_parts;

    /*
     * Ciphertext of the most recently accessed unit.  The eMMC model issues
     * one request per 512 byte block, so without this every sector access
     * would read and encrypt a whole unit.  Protected by @lock, which also
     * serializes the read-modify-write of partially written units.
     */
    CoMutex lock;
    uint8_t *cache;
    uint8_t *bounce;
    const NxbisPartition *cache_part;
    uint64_t cache_unit;
    bool cache_valid;
} BDRVNxbisState;

static QemuOptsList nxbis_runtime_opts = {
    .name = "nxbis",
    .head = QTAILQ_HEAD_INITIALIZER(nxbis_runtime_opts.head),
    .desc = {
        {
            .name = "user-offset",
            .type = QEMU_OPT_SIZE,
            .help = "offset of the USER area (GPT) in the image",
        },
        { .name = "bis-key0-secret", .type = QEMU_OPT_STRING,
          .help = "ID of the secret holding BIS key 0 (PRODINFO, PRODINFOF)" },
        { .name = "bis-key1-secret", .type = QEMU_OPT_STRING,
          .help = "ID of the secret holding BIS key 1 (SAFE)" },
        { .name = "bis-key2-secret", .type = QEMU_OPT_STRING,
          .help = "ID of the secret holding BIS key 2 (SYSTEM)" },
        { .name = "bis-key3-secret", .type = QEMU_OPT_STRING,
          .help = "ID of the secret holding BIS key 3 (USER)" },
        { /* end of list */ }
    },
};

static const char *const nxbis_strong_runtime_opts[] = {
    "user-offset",
    "bis-key0-secret",
    "bis-key1-secret",
    "bis-key2-secret",
    "bis-key3-secret",

    NULL
};

static int nxbis_xts(QCryptoCipher *cipher, uint64_t unit, uint8_t *buf,
                     size_t len, bool encrypt, Error **errp)
{
    uint8_t iv[16] = { 0 };

    stq_be_p(&iv[8], unit);
    if (qcrypto_cipher_setiv(cipher, iv, sizeof(iv), errp) < 0) {
        return -EIO;
    }
    if (encrypt) {
        return qcrypto_cipher_encrypt(cipher, buf, buf, len, errp) < 0 ?
               -EIO : 0;
    }
    return qcrypto_cipher_decrypt(cipher, buf, buf, len, errp) < 0 ? -EIO : 0;
}

static int nxbis_load_keys(BDRVNxbisState *s, QemuOpts *opts, Error **errp)
{
    for (int i = 0; i < NXBIS_NUM_KEYS; i++) {
        g_autofree char *optname = g_strdup_printf("bis-key%d-secret", i);
        const char *secret = qemu_opt_get(opts, optname);
        g_autofree uint8_t *key = NULL;
        size_t keylen;

        if (!secret) {
            continue;
        }
        if (qcrypto_secret_lookup(secret, &key, &keylen, errp) < 0) {
            return -EINVAL;
        }
        if (keylen != NXBIS_KEY_SIZE) {
            error_setg(errp, "BIS key %d must be %d bytes, secret '%s' has %zu",
                       i, NXBIS_KEY_SIZE, secret, keylen);
            return -EINVAL;
        }
        s->ciphers[i] = qcrypto_cipher_new(QCRYPTO_CIPHER_ALG_AES_128,
                                           QCRYPTO_CIPHER_MODE_XTS,
                                           key, keylen, errp);
        if (!s->ciphers[i]) {
            return -EINVAL;
        }
    }
    return 0;
}

static int nxbis_part_cmp(const void *a, const void *b)
{
    const NxbisPartition *pa = a, *pb = b;

    return pa->start < pb->start ? -1 : pa->start > pb->start;
}

static int GRAPH_RDLOCK
nxbis_parse_gpt(BlockDriverState *bs, uint64_t user_offset, Error **errp)
{
    BDRVNxbisState *s = bs->opaque;
    uint8_t hdr[BDRV_SECTOR_SIZE];
    g_autofree uint8_t *entries = NULL;
    uint64_t entries_lba;
    uint32_t nb_entries, entry_size;
    int64_t image_len;
    int ret;

    image_len = bdrv_getlength(bs->file->bs);
    if (image_len < 0) {
        error_setg_errno(errp, -image_len, "Could not get image length");
        return image_len;
    }
    if (user_offset + 2 * BDRV_SECTOR_SIZE > image_len) {
        warn_report("nxbis: image too small for a GPT at 0x%" PRIx64
                    ", nothing will be encrypted", user_offset);
        return 0;
    }

    ret = bdrv_pread(bs->file, user_offset + BDRV_SECTOR_SIZE, sizeof(hdr),
                     hdr, 0);
    if (ret < 0) {
        error_setg_errno(errp, -ret, "Could not read GPT header");
        return ret;
    }
    if (memcmp(hdr, GPT_SIGNATURE, 8)) {
        warn_report("nxbis: no GPT at 0x%" PRIx64 ", nothing will be encrypted",
                    (uint64_t)(user_offset + BDRV_SECTOR_SIZE));
        return 0;
    }

    entries_lba = ldq_le_p(&hdr[0x48]);
    nb_entries = ldl_le_p(&hdr[0x50]);
    entry_size = ldl_le_p(&hdr[0x54]);
    if (entry_size < 0x80 || entry_size % 8 ||
        (uint64_t)nb_entries * entry_size > GPT_MAX_ENTRIES_SIZE) {
        error_setg(errp, "Invalid GPT entry array (%u entries of %u bytes)",
                   nb_entries, entry_size);
        return -EINVAL;
    }

    entries = g_malloc(nb_entries * entry_size);
    ret = bdrv_pread(bs->file, user_offset + entries_lba * BDRV_SECTOR_SIZE,
                     nb_entries * entry_size, entries, 0);
    if (ret < 0) {
        error_setg_errno(errp, -ret, "Could not read GPT entries");
        return ret;
    }

    s->parts = g_new0(NxbisPartition, nb_entries);
    for (uint32_t i = 0; i < nb_entries; i++) {
        const uint8_t *e = &entries[i * entry_size];
        NxbisPartition *p = &s->parts[s->nb_parts];
        uint64_t first_lba = ldq_le_p(&e[0x20]);
        uint64_t last_lba = ldq_le_p(&e[0x28]);
        int key = -1;

        if (buffer_is_zero(e, 16)) {
            continue; /* unused entry: type GUID is zero */
        }
        for (int c = 0; c < GPT_NAME_CHARS; c++) {
            uint16_t ch = lduw_le_p(&e[0x38 + 2 * c]);
            if (!ch) {
                break;
            }
            p->name[c] = ch < 0x80 ? ch : '?';
        }
        p->start = user_offset + first_lba * BDRV_SECTOR_SIZE;
        p->end = user_offset + (last_lba + 1) * BDRV_SECTOR_SIZE;
        if (last_lba < first_lba || p->end > image_len) {
            error_setg(errp, "GPT partition '%s' (LBA %" PRIu64 "-%" PRIu64
                       ") is outside the image", p->name, first_lba, last_lba);
            return -EINVAL;
        }

        for (size_t k = 0; k < ARRAY_SIZE(nxbis_partition_keys); k++) {
            if (!strcmp(p->name, nxbis_partition_keys[k].name)) {
                key = nxbis_partition_keys[k].key;
            }
        }
        if (key >= 0) {
            if (!s->ciphers[key]) {
                error_setg(errp, "Partition '%s' is encrypted with BIS key %d, "
                           "but bis-key%d-secret is not set", p->name, key, key);
                return -EINVAL;
            }
            p->cipher = s->ciphers[key];
        }
        s->nb_parts++;
    }

    qsort(s->parts, s->nb_parts, sizeof(*s->parts), nxbis_part_cmp);
    for (int i = 1; i < s->nb_parts; i++) {
        if (s->parts[i].start < s->parts[i - 1].end) {
            error_setg(errp, "GPT partitions '%s' and '%s' overlap",
                       s->parts[i - 1].name, s->parts[i].name);
            return -EINVAL;
        }
    }
    return 0;
}

static int GRAPH_UNLOCKED
nxbis_open(BlockDriverState *bs, QDict *options, int flags,
                      Error **errp)
{
    BDRVNxbisState *s = bs->opaque;
    QemuOpts *opts;
    uint64_t user_offset;
    int ret;

    GLOBAL_STATE_CODE();

    ret = bdrv_open_file_child(NULL, options, "file", bs, errp);
    if (ret < 0) {
        return ret;
    }

    GRAPH_RDLOCK_GUARD_MAINLOOP();

    opts = qemu_opts_create(&nxbis_runtime_opts, NULL, 0, &error_abort);
    if (!qemu_opts_absorb_qdict(opts, options, errp)) {
        ret = -EINVAL;
        goto out;
    }

    user_offset = qemu_opt_get_size(opts, "user-offset",
                                    NXBIS_DEFAULT_USER_OFFSET);
    if (!QEMU_IS_ALIGNED(user_offset, BDRV_SECTOR_SIZE)) {
        error_setg(errp, "user-offset must be a multiple of %d",
                   (int)BDRV_SECTOR_SIZE);
        ret = -EINVAL;
        goto out;
    }

    ret = nxbis_load_keys(s, opts, errp);
    if (ret < 0) {
        goto out;
    }
    ret = nxbis_parse_gpt(bs, user_offset, errp);
    if (ret < 0) {
        goto out;
    }

    s->cache = qemu_try_blockalign(bs->file->bs, NXBIS_UNIT_SIZE);
    s->bounce = qemu_try_blockalign(bs->file->bs, NXBIS_UNIT_SIZE);
    if (!s->cache || !s->bounce) {
        error_setg(errp, "Could not allocate buffers");
        ret = -ENOMEM;
        goto out;
    }
    qemu_co_mutex_init(&s->lock);
    ret = 0;

out:
    qemu_opts_del(opts);
    return ret;
}

static void nxbis_close(BlockDriverState *bs)
{
    BDRVNxbisState *s = bs->opaque;

    for (int i = 0; i < NXBIS_NUM_KEYS; i++) {
        qcrypto_cipher_free(s->ciphers[i]);
    }
    g_free(s->parts);
    qemu_vfree(s->cache);
    qemu_vfree(s->bounce);
}

/*
 * Return the partition containing @offset, or NULL if it is not inside one.
 * *@end is set to the end of the region (partition or gap) @offset is in.
 */
static const NxbisPartition *nxbis_find_part(BDRVNxbisState *s,
                                             uint64_t offset, uint64_t *end)
{
    for (int i = 0; i < s->nb_parts; i++) {
        const NxbisPartition *p = &s->parts[i];

        if (offset < p->start) {
            *end = p->start;
            return NULL;
        }
        if (offset < p->end) {
            *end = p->end;
            return p;
        }
    }
    *end = UINT64_MAX;
    return NULL;
}

/* Make s->cache hold the ciphertext of unit @unit of @p. */
static int coroutine_fn GRAPH_RDLOCK
nxbis_load_unit(BlockDriverState *bs, const NxbisPartition *p, uint64_t unit,
                uint64_t unit_len)
{
    BDRVNxbisState *s = bs->opaque;
    Error *err = NULL;
    int ret;

    if (s->cache_valid && s->cache_part == p && s->cache_unit == unit) {
        return 0;
    }

    s->cache_valid = false;
    ret = bdrv_co_pread(bs->file, p->start + unit * NXBIS_UNIT_SIZE, unit_len,
                        s->cache, 0);
    if (ret < 0) {
        return ret;
    }
    ret = nxbis_xts(p->cipher, unit, s->cache, unit_len, true, &err);
    if (ret < 0) {
        error_report_err(err);
        return ret;
    }

    s->cache_part = p;
    s->cache_unit = unit;
    s->cache_valid = true;
    return 0;
}

static int coroutine_fn GRAPH_RDLOCK
nxbis_co_preadv_part(BlockDriverState *bs, int64_t offset, int64_t bytes,
                     QEMUIOVector *qiov, size_t qiov_offset,
                     BdrvRequestFlags flags)
{
    BDRVNxbisState *s = bs->opaque;

    while (bytes) {
        uint64_t region_end;
        const NxbisPartition *p = nxbis_find_part(s, offset, &region_end);
        uint64_t unit, unit_start, unit_len, n;
        int ret;

        if (!p || !p->cipher) {
            n = MIN(bytes, region_end - offset);
            ret = bdrv_co_preadv_part(bs->file, offset, n, qiov, qiov_offset,
                                      flags);
            if (ret < 0) {
                return ret;
            }
        } else {
            unit = (offset - p->start) / NXBIS_UNIT_SIZE;
            unit_start = p->start + unit * NXBIS_UNIT_SIZE;
            unit_len = MIN(NXBIS_UNIT_SIZE, p->end - unit_start);
            n = MIN(bytes, unit_start + unit_len - offset);

            WITH_QEMU_LOCK_GUARD(&s->lock) {
                ret = nxbis_load_unit(bs, p, unit, unit_len);
                if (ret < 0) {
                    return ret;
                }
                qemu_iovec_from_buf(qiov, qiov_offset,
                                    s->cache + (offset - unit_start), n);
            }
        }

        offset += n;
        qiov_offset += n;
        bytes -= n;
    }
    return 0;
}

static int coroutine_fn GRAPH_RDLOCK
nxbis_write_unit(BlockDriverState *bs, const NxbisPartition *p, uint64_t unit,
                 uint64_t unit_len, uint64_t skip, uint64_t n,
                 QEMUIOVector *qiov, size_t qiov_offset)
{
    BDRVNxbisState *s = bs->opaque;
    uint64_t unit_start = p->start + unit * NXBIS_UNIT_SIZE;
    Error *err = NULL;
    int ret;

    if (skip == 0 && n == unit_len) {
        s->cache_part = p;
        s->cache_unit = unit;
        s->cache_valid = true;
    } else {
        ret = nxbis_load_unit(bs, p, unit, unit_len);
        if (ret < 0) {
            return ret;
        }
    }
    qemu_iovec_to_buf(qiov, qiov_offset, s->cache + skip, n);

    /*
     * XTS needs the whole unit to derive the per-block tweaks, but each
     * 16 byte block decrypts independently, so only the plaintext of the
     * bytes the guest wrote has to be written back.
     */
    memcpy(s->bounce, s->cache, unit_len);
    ret = nxbis_xts(p->cipher, unit, s->bounce, unit_len, false, &err);
    if (ret < 0) {
        error_report_err(err);
    } else {
        ret = bdrv_co_pwrite(bs->file, unit_start + skip, n, s->bounce + skip,
                             0);
    }
    if (ret < 0) {
        s->cache_valid = false;
    }
    return ret;
}

static int coroutine_fn GRAPH_RDLOCK
nxbis_co_pwritev_part(BlockDriverState *bs, int64_t offset, int64_t bytes,
                      QEMUIOVector *qiov, size_t qiov_offset,
                      BdrvRequestFlags flags)
{
    BDRVNxbisState *s = bs->opaque;

    while (bytes) {
        uint64_t region_end;
        const NxbisPartition *p = nxbis_find_part(s, offset, &region_end);
        uint64_t unit, unit_start, unit_len, n;
        int ret = 0;

        if (!p || !p->cipher) {
            n = MIN(bytes, region_end - offset);
            ret = bdrv_co_pwritev_part(bs->file, offset, n, qiov, qiov_offset,
                                       0);
        } else {
            unit = (offset - p->start) / NXBIS_UNIT_SIZE;
            unit_start = p->start + unit * NXBIS_UNIT_SIZE;
            unit_len = MIN(NXBIS_UNIT_SIZE, p->end - unit_start);
            n = MIN(bytes, unit_start + unit_len - offset);

            WITH_QEMU_LOCK_GUARD(&s->lock) {
                ret = nxbis_write_unit(bs, p, unit, unit_len,
                                       offset - unit_start, n,
                                       qiov, qiov_offset);
            }
        }
        if (ret < 0) {
            return ret;
        }

        offset += n;
        qiov_offset += n;
        bytes -= n;
    }
    return 0;
}

static int64_t coroutine_fn GRAPH_RDLOCK
nxbis_co_getlength(BlockDriverState *bs)
{
    return bdrv_co_getlength(bs->file->bs);
}

static void nxbis_refresh_limits(BlockDriverState *bs, Error **errp)
{
    bs->bl.request_alignment = BDRV_SECTOR_SIZE;
}

static int nxbis_reopen_prepare(BDRVReopenState *state,
                                BlockReopenQueue *queue, Error **errp)
{
    /* Keys and the partition table are fixed at open time. */
    return 0;
}

static BlockDriver bdrv_nxbis = {
    .format_name            = "nxbis",
    .instance_size          = sizeof(BDRVNxbisState),

    .bdrv_open              = nxbis_open,
    .bdrv_close             = nxbis_close,
    .bdrv_reopen_prepare    = nxbis_reopen_prepare,
    .bdrv_child_perm        = bdrv_default_perms,
    .bdrv_refresh_limits    = nxbis_refresh_limits,

    .bdrv_co_preadv_part    = nxbis_co_preadv_part,
    .bdrv_co_pwritev_part   = nxbis_co_pwritev_part,
    .bdrv_co_getlength      = nxbis_co_getlength,

    .is_format              = true,
    .strong_runtime_opts    = nxbis_strong_runtime_opts,
};

static void bdrv_nxbis_init(void)
{
    bdrv_register(&bdrv_nxbis);
}

block_init(bdrv_nxbis_init);
