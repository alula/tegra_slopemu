/*
 * Broadcom FullMAC firmware command processor.
 *
 * Ioctl numbers, iovar names and the layouts of events and BSS
 * descriptions follow Broadcom's bcmdhd (wlioctl.h, bcmevent.h), as
 * spoken by firmware 7.35.252.108.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "qemu/osdep.h"

#include "qemu/bswap.h"
#include "qemu/cutils.h"
#include "qemu/log.h"

#include "hw/arm/trace.h"
#include "wl.h"

/* Ioctls. */
#define WLC_GET_MAGIC           0
#define WLC_GET_VERSION         1
#define WLC_UP                  2
#define WLC_DOWN                3
#define WLC_GET_BSSID           23
#define WLC_GET_SSID            25
#define WLC_SET_SSID            26
#define WLC_GET_CHANNEL         29
#define WLC_SCAN                50
#define WLC_SCAN_RESULTS        51
#define WLC_DISASSOC            52
#define WLC_GET_REVINFO         98
#define WLC_GET_RSSI            127
#define WLC_GET_BSS_INFO        136
#define WLC_GET_BANDLIST        140
#define WLC_GET_VALID_CHANNELS  217
#define WLC_GET_VAR             262
#define WLC_SET_VAR             263
#define WLC_IOCTL_MAGIC         0x14e46c77
#define WLC_IOCTL_VERSION       2

#define BCME_OK                 0
#define BCME_BADARG             -2
#define BCME_NOTASSOCIATED      -17
#define BCME_UNSUPPORTED        -23

/* Events. */
#define ETHER_TYPE_BRCM         0x886c
#define BCMILCP_SUBTYPE_VENDOR_LONG 0x8001
#define BCMILCP_BCM_SUBTYPE_EVENT 1
#define BCM_EVENT_MSG_VERSION   2
#define BCM_EVENT_HDR_LEN       72
/* Events end in two bytes of padding. */
#define BCM_EVENT_PAD           2
#define WLC_E_SET_SSID          0
#define WLC_E_JOIN              1
#define WLC_E_AUTH              3
#define WLC_E_ASSOC             7
#define WLC_E_DISASSOC          11
#define WLC_E_LINK              16
#define WLC_E_SCAN_COMPLETE     26
#define WLC_E_IF                54
#define WLC_E_ESCAN_RESULT      69
#define WLC_E_STATUS_SUCCESS    0
#define WLC_E_STATUS_NO_NETWORKS 3
#define WLC_E_STATUS_PARTIAL    8
#define WLC_EVENT_MSG_LINK      0x01
#define WLC_E_IF_ADD            1

#define ESCAN_ACTION_START      1
#define ESCAN_RESULT_HDR        12
#define BSS_INFO_VERSION        109
#define BSS_INFO_FIXED_LEN      132

#define WLC_BAND_5G             1
#define WL_CHAN_VALID_HW        BIT(0)
#define WL_CHAN_VALID_SW        BIT(1)
#define WL_CHAN_BAND_5G         BIT(2)
#define WLC_BAND_2G             2

#define SCAN_DELAY_MS           50
#define JOIN_DELAY_MS           20

#define FW_VER_STRING   "wl0: Aug 29 2021 19:24:39 version 7.35.252.108 (c216b7c) " \
                        "FWID 01-1be69227"

/* 2.4 GHz channels 1-13, then 5 GHz UNII-1. */
static const uint8_t channels[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 36, 40, 44, 48 };
#define CHANSPEC_20MHZ(ch)  ((ch) <= 14 ? 0x1000 | (ch) : 0xd000 | (ch))

/* The access point. */
static const uint8_t ap_bssid[6] = { 0x02, 0x00, 0x00, 0x00, 0x00, 0x01 };
#define AP_CHANNEL              6
#define AP_RSSI                 -40

#define wl_log(fmt, ...) \
    qemu_log_mask(LOG_UNIMP, "bcm4356: " fmt "\n", ## __VA_ARGS__)

static void wl_event(BcmWl *wl, uint32_t type, uint32_t status, uint16_t flags,
                     const uint8_t *addr, const void *data, uint32_t datalen)
{
    uint8_t p[BCM_WL_EVENT_MAX_LEN] = { 0 };
    uint32_t len = BCM_EVENT_HDR_LEN + datalen + BCM_EVENT_PAD;

    bool enabled = type / 8 >= WLC_EVENT_MASK_LEN || (wl->event_mask[type / 8] & BIT(type % 8));

    trace_bcm4356_wl_event(type, status, enabled);
    if (!enabled) {
        return;
    }
    if (len > sizeof(p)) {
        wl_log("event %u too long", type);
        return;
    }

    /* Ethernet and Broadcom headers. */
    memcpy(p, wl->mac, 6);
    memcpy(p + 6, wl->mac, 6);
    stw_be_p(p + 12, ETHER_TYPE_BRCM);
    stw_be_p(p + 14, BCMILCP_SUBTYPE_VENDOR_LONG);
    stw_be_p(p + 16, len - 18);
    p[20] = 0x10; /* Broadcom OUI 00:10:18 */
    p[21] = 0x18;
    stw_be_p(p + 22, BCMILCP_BCM_SUBTYPE_EVENT);
    /* wl_event_msg_t */
    stw_be_p(p + 24, BCM_EVENT_MSG_VERSION);
    stw_be_p(p + 26, flags);
    stl_be_p(p + 28, type);
    stl_be_p(p + 32, status);
    stl_be_p(p + 44, datalen);
    if (addr) {
        memcpy(p + 48, addr, 6);
    }
    memcpy(p + 54, "wlan0", 5);
    if (datalen) {
        memcpy(p + BCM_EVENT_HDR_LEN, data, datalen);
    }
    wl->ops->event(wl->opaque, p, len);
}

/* A wl_bss_info_t (version 109) for the access point; returns its length. */
static size_t ap_bss_info(BcmWl *wl, uint8_t *p)
{
    static const uint8_t rates[] = { 0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24,
                                     0x30, 0x48, 0x60, 0x6c };
    size_t ssid_len = MIN(strlen(wl->ssid), 32);
    uint8_t *ie = p + BSS_INFO_FIXED_LEN;
    size_t ie_len = 0;

    ie[ie_len++] = 0; /* SSID */
    ie[ie_len++] = ssid_len;
    memcpy(ie + ie_len, wl->ssid, ssid_len);
    ie_len += ssid_len;
    ie[ie_len++] = 1; /* supported rates */
    ie[ie_len++] = 8;
    memcpy(ie + ie_len, rates, 8);
    ie_len += 8;
    ie[ie_len++] = 3; /* DS parameter set */
    ie[ie_len++] = 1;
    ie[ie_len++] = AP_CHANNEL;
    ie[ie_len++] = 50; /* extended supported rates */
    ie[ie_len++] = 4;
    memcpy(ie + ie_len, rates + 8, 4);
    ie_len += 4;

    size_t length = ROUND_UP(BSS_INFO_FIXED_LEN + ie_len, 4);
    memset(p, 0, BSS_INFO_FIXED_LEN);
    memset(p + BSS_INFO_FIXED_LEN + ie_len, 0, length - BSS_INFO_FIXED_LEN - ie_len);
    stl_le_p(p + 0, BSS_INFO_VERSION);
    stl_le_p(p + 4, length);
    memcpy(p + 8, ap_bssid, 6);
    stw_le_p(p + 14, 100); /* beacon period */
    stw_le_p(p + 16, 0x0401); /* ESS, short slot time */
    p[18] = ssid_len;
    memcpy(p + 19, wl->ssid, ssid_len);
    stl_le_p(p + 52, sizeof(rates));
    memcpy(p + 56, rates, sizeof(rates));
    stw_le_p(p + 72, CHANSPEC_20MHZ(AP_CHANNEL));
    p[76] = 1; /* DTIM period */
    stw_le_p(p + 78, (uint16_t)AP_RSSI);
    p[80] = (uint8_t)-90; /* noise */
    p[88] = AP_CHANNEL;
    stw_le_p(p + 116, BSS_INFO_FIXED_LEN); /* IE offset */
    stl_le_p(p + 120, ie_len);
    stw_le_p(p + 124, 50); /* SNR */
    return length;
}

static void scan_done(void *opaque)
{
    BcmWl *wl = opaque;
    uint8_t buf[BCM_WL_EVENT_MAX_LEN - BCM_EVENT_HDR_LEN - BCM_EVENT_PAD];

    if (!wl->scan_escan) {
        wl_event(wl, WLC_E_SCAN_COMPLETE, WLC_E_STATUS_SUCCESS, 0, NULL, NULL, 0);
        return;
    }

    /* One partial result per BSS, then the end of the scan. */
    size_t len = ESCAN_RESULT_HDR + ap_bss_info(wl, buf + ESCAN_RESULT_HDR);
    stl_le_p(buf + 0, len);
    stl_le_p(buf + 4, BSS_INFO_VERSION);
    stw_le_p(buf + 8, wl->scan_sync_id);
    stw_le_p(buf + 10, 1);
    wl_event(wl, WLC_E_ESCAN_RESULT, WLC_E_STATUS_PARTIAL, 0, NULL, buf, len);

    stl_le_p(buf + 0, ESCAN_RESULT_HDR);
    stw_le_p(buf + 10, 0);
    wl_event(wl, WLC_E_ESCAN_RESULT, WLC_E_STATUS_SUCCESS, 0, NULL, buf, ESCAN_RESULT_HDR);
}

static void start_scan(BcmWl *wl, bool escan, uint16_t sync_id)
{
    wl->scan_escan = escan;
    wl->scan_sync_id = sync_id;
    trace_bcm4356_wl_scan(escan, sync_id);
    timer_mod(wl->scan_timer, qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + SCAN_DELAY_MS);
}

static void join_done(void *opaque)
{
    BcmWl *wl = opaque;

    if (wl->join_ssid_len != strlen(wl->ssid) ||
        memcmp(wl->join_ssid, wl->ssid, wl->join_ssid_len)) {
        wl_event(wl, WLC_E_SET_SSID, WLC_E_STATUS_NO_NETWORKS, 0, NULL, NULL, 0);
        return;
    }
    wl->associated = true;
    wl_event(wl, WLC_E_AUTH, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
    wl_event(wl, WLC_E_ASSOC, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
    /* HOS takes the association from this one; it ignores the link event. */
    wl_event(wl, WLC_E_JOIN, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
    wl_event(wl, WLC_E_LINK, WLC_E_STATUS_SUCCESS, WLC_EVENT_MSG_LINK, ap_bssid, NULL, 0);
    wl_event(wl, WLC_E_SET_SSID, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
    wl->ops->link(wl->opaque, true);
}

/* Starts from a wlc_ssid_t, as in WLC_SET_SSID and the "join" iovar. */
static void start_join(BcmWl *wl, const uint8_t *ssid, uint32_t len)
{
    if (len < 36) {
        return;
    }
    wl->join_ssid_len = MIN(ldl_le_p(ssid), 32);
    memcpy(wl->join_ssid, ssid + 4, wl->join_ssid_len);
    wl_log("join \"%.*s\"", wl->join_ssid_len, wl->join_ssid);
    timer_mod(wl->join_timer, qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + JOIN_DELAY_MS);
}

static void disassociate(BcmWl *wl)
{
    if (wl->associated) {
        wl->associated = false;
        wl_event(wl, WLC_E_DISASSOC, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
        wl_event(wl, WLC_E_LINK, WLC_E_STATUS_SUCCESS, 0, ap_bssid, NULL, 0);
        wl->ops->link(wl->opaque, false);
    }
}

static uint32_t put_u32_list(uint8_t *out, const uint32_t *val, uint32_t count)
{
    stl_le_p(out, count);
    for (uint32_t i = 0; i < count; i++) {
        stl_le_p(out + 4 + 4 * i, val[i]);
    }
    return 4 + 4 * count;
}

static int iovar_get(BcmWl *wl, const char *name, const uint8_t *param, uint32_t param_len,
                     uint8_t *out, uint32_t out_max, uint32_t *out_len)
{
    uint32_t list[ARRAY_SIZE(channels)];

    if (!strcmp(name, "ver")) {
        pstrcpy((char *)out, out_max, FW_VER_STRING "\n");
        *out_len = strlen((char *)out) + 1;
    } else if (!strcmp(name, "cur_etheraddr")) {
        memcpy(out, wl->mac, 6);
        *out_len = 6;
    } else if (!strcmp(name, "event_msgs")) {
        memcpy(out, wl->event_mask, WLC_EVENT_MASK_LEN);
        *out_len = WLC_EVENT_MASK_LEN;
    } else if (!strcmp(name, "clmver")) {
        pstrcpy((char *)out, out_max, "API: 12.2\nData: 9.10.39\nCompiler: 1.29.4\n");
        *out_len = strlen((char *)out) + 1;
    } else if (!strcmp(name, "country")) {
        /* wl_country_t: abbreviation, revision, code. */
        memcpy(out, wl->country, 4);
        memcpy(out + 8, wl->country, 4);
        *out_len = 12;
    } else if (!strcmp(name, "chanspecs")) {
        for (int i = 0; i < ARRAY_SIZE(channels); i++) {
            list[i] = CHANSPEC_20MHZ(channels[i]);
        }
        *out_len = put_u32_list(out, list, ARRAY_SIZE(channels));
    } else if (!strcmp(name, "per_chan_info") && param_len >= 4) {
        uint16_t chanspec = ldl_le_p(param);
        uint32_t flags = WL_CHAN_VALID_HW | WL_CHAN_VALID_SW;
        if ((chanspec & 0xff) > 14) {
            flags |= WL_CHAN_BAND_5G;
        }
        stl_le_p(out, flags);
        *out_len = 4;
    } else if (!strcmp(name, "chanspec")) {
        stl_le_p(out, CHANSPEC_20MHZ(AP_CHANNEL));
        *out_len = 4;
    } else if (!strcmp(name, "nmode") || !strcmp(name, "mimo_bw_cap")) {
        stl_le_p(out, 1);
        *out_len = 4;
    } else if (!strcmp(name, "tcpka_conn_add")) {
        /*
         * The ID of the TCP keep-alive offloaded for sleep; HOS refuses to
         * enable connection 0 and then gives up keeping the chip alive.
         */
        stl_le_p(out, 1);
        *out_len = 4;
    } else if (!strcmp(name, "wowl_activate")) {
        /* Wake on WLAN armed for the host's sleep. */
        stl_le_p(out, 1);
        *out_len = 4;
    } else if (!strcmp(name, "rxbufpost_sz") || !strcmp(name, "wlc_ver") ||
               !strncmp(name, "bus:", 4)) {
        return BCME_UNSUPPORTED;
    } else {
        wl_log("unhandled GET_VAR \"%s\" (%u bytes)", name, out_max);
        *out_len = MIN(out_max, 4);
    }
    return BCME_OK;
}

static int iovar_set(BcmWl *wl, const char *name, const uint8_t *val, uint32_t len)
{
    if (!strcmp(name, "cur_etheraddr") && len >= 6) {
        memcpy(wl->mac, val, 6);
        wl->ops->set_mac(wl->opaque, wl->mac);
    } else if (!strcmp(name, "event_msgs") && len >= WLC_EVENT_MASK_LEN) {
        memcpy(wl->event_mask, val, WLC_EVENT_MASK_LEN);
    } else if (!strcmp(name, "country") && len >= 4) {
        memcpy(wl->country, val, 3);
    } else if (!strcmp(name, "escan") && len >= 8) {
        /* wl_escan_params_t: version, action, sync ID, scan parameters. */
        if (lduw_le_p(val + 4) == ESCAN_ACTION_START) {
            start_scan(wl, true, lduw_le_p(val + 6));
        }
    } else if (!strcmp(name, "join")) {
        start_join(wl, val, len);
    } else if (!strncmp(name, "bus:", 4)) {
        return BCME_UNSUPPORTED;
    } else {
        wl_log("unhandled SET_VAR \"%s\" (%u bytes)", name, len);
    }
    return BCME_OK;
}

int bcm_wl_ioctl(BcmWl *wl, uint32_t cmd, const uint8_t *in, uint32_t in_len,
                 uint8_t *out, uint32_t out_max, uint32_t *out_len)
{
    uint32_t list[ARRAY_SIZE(channels)];

    *out_len = 0;

    switch (cmd) {
    case WLC_GET_VAR:
    case WLC_SET_VAR: {
        size_t name_len = strnlen((const char *)in, in_len);
        if (name_len == in_len) {
            return BCME_BADARG;
        }
        if (cmd == WLC_GET_VAR) {
            return iovar_get(wl, (const char *)in, in + name_len + 1, in_len - name_len - 1,
                             out, out_max, out_len);
        }
        return iovar_set(wl, (const char *)in, in + name_len + 1, in_len - name_len - 1);
    }
    case WLC_GET_MAGIC:
        stl_le_p(out, WLC_IOCTL_MAGIC);
        *out_len = 4;
        return BCME_OK;
    case WLC_GET_VERSION:
        stl_le_p(out, WLC_IOCTL_VERSION);
        *out_len = 4;
        return BCME_OK;
    case WLC_UP: {
        /*
         * The primary interface comes up. HOS refuses to scan until it has
         * seen this, as wl_event_data_if: ifidx, opcode, reserved, bssidx,
         * role.
         */
        static const uint8_t if_add[5] = { 0, WLC_E_IF_ADD, 0, 0, 0 };
        wl_event(wl, WLC_E_IF, WLC_E_STATUS_SUCCESS, 0, wl->mac, if_add, sizeof(if_add));
        return BCME_OK;
    }
    case WLC_DOWN:
    case WLC_DISASSOC:
        disassociate(wl);
        return BCME_OK;
    case WLC_GET_BSSID:
        if (!wl->associated) {
            return BCME_NOTASSOCIATED;
        }
        memcpy(out, ap_bssid, 6);
        *out_len = 6;
        return BCME_OK;
    case WLC_GET_SSID:
        if (wl->associated) {
            stl_le_p(out, wl->join_ssid_len);
            memcpy(out + 4, wl->join_ssid, wl->join_ssid_len);
        }
        *out_len = 36;
        return BCME_OK;
    case WLC_SET_SSID:
        start_join(wl, in, in_len);
        return BCME_OK;
    case WLC_GET_CHANNEL:
        /* channel_info_t: hardware, target and scan channel. */
        stl_le_p(out, AP_CHANNEL);
        stl_le_p(out + 4, AP_CHANNEL);
        *out_len = 12;
        return BCME_OK;
    case WLC_SCAN:
        start_scan(wl, false, 0);
        return BCME_OK;
    case WLC_SCAN_RESULTS: {
        size_t len = 12 + ap_bss_info(wl, out + 12);
        stl_le_p(out, len);
        stl_le_p(out + 4, BSS_INFO_VERSION);
        stl_le_p(out + 8, 1);
        *out_len = len;
        return BCME_OK;
    }
    case WLC_GET_VALID_CHANNELS:
        for (int i = 0; i < ARRAY_SIZE(channels); i++) {
            list[i] = channels[i];
        }
        *out_len = put_u32_list(out, list, ARRAY_SIZE(channels));
        return BCME_OK;
    case WLC_GET_BANDLIST:
        list[0] = WLC_BAND_5G;
        list[1] = WLC_BAND_2G;
        *out_len = put_u32_list(out, list, 2);
        return BCME_OK;
    case WLC_GET_REVINFO:
        /* wlc_rev_info_t */
        stl_le_p(out + 0, BCM_VENDOR_ID);
        stl_le_p(out + 4, BCM4356_DEVICE_ID);
        stl_le_p(out + 12, BCM4356_CHIP_REV);
        stl_le_p(out + 16, 43); /* D11 core revision */
        stl_le_p(out + 40, 1); /* PCI bus */
        stl_le_p(out + 44, BCM4356_CHIP_ID);
        stl_le_p(out + 48, 11); /* AC PHY */
        *out_len = 68;
        return BCME_OK;
    case WLC_GET_RSSI:
        stl_le_p(out, wl->associated ? AP_RSSI : 0);
        *out_len = 10;
        return BCME_OK;
    case WLC_GET_BSS_INFO:
        if (!wl->associated) {
            return BCME_NOTASSOCIATED;
        }
        stl_le_p(out, out_max);
        *out_len = 4 + ap_bss_info(wl, out + 4);
        return BCME_OK;
    }
    wl_log("unhandled ioctl %u (in %u, out %u)", cmd, in_len, out_max);
    *out_len = MIN(out_max, 4);
    return BCME_OK;
}

void bcm_wl_reset(BcmWl *wl)
{
    wl->associated = false;
    wl->join_ssid_len = 0;
    memcpy(wl->country, "XZ\0", sizeof(wl->country));
    memset(wl->event_mask, 0xff, sizeof(wl->event_mask));
    timer_del(wl->scan_timer);
    timer_del(wl->join_timer);
}

static int bcm_wl_post_load(void *opaque, int version_id)
{
    BcmWl *wl = opaque;

    if (wl->join_ssid_len > sizeof(wl->join_ssid)) {
        return -EINVAL;
    }
    wl->ops->set_mac(wl->opaque, wl->mac);
    return 0;
}

const VMStateDescription vmstate_bcm_wl = {
    .name = "bcm4356/wl",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = bcm_wl_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT8_ARRAY(mac, BcmWl, 6),
        VMSTATE_TIMER_PTR(scan_timer, BcmWl),
        VMSTATE_TIMER_PTR(join_timer, BcmWl),
        VMSTATE_BOOL(associated, BcmWl),
        VMSTATE_BOOL(scan_escan, BcmWl),
        VMSTATE_UINT16(scan_sync_id, BcmWl),
        VMSTATE_UINT8_ARRAY(join_ssid, BcmWl, 32),
        VMSTATE_UINT8(join_ssid_len, BcmWl),
        VMSTATE_BUFFER(country, BcmWl),
        VMSTATE_UINT8_ARRAY(event_mask, BcmWl, WLC_EVENT_MASK_LEN),
        VMSTATE_END_OF_LIST()
    }
};

void bcm_wl_init(BcmWl *wl, const BcmWlOps *ops, void *opaque, const char *ssid,
                 const uint8_t *mac)
{
    wl->ops = ops;
    wl->opaque = opaque;
    wl->ssid = ssid;
    memcpy(wl->mac, mac, 6);
    wl->scan_timer = timer_new_ms(QEMU_CLOCK_VIRTUAL, scan_done, wl);
    wl->join_timer = timer_new_ms(QEMU_CLOCK_VIRTUAL, join_done, wl);
    bcm_wl_reset(wl);
}

void bcm_wl_cleanup(BcmWl *wl)
{
    timer_free(wl->scan_timer);
    timer_free(wl->join_timer);
}
