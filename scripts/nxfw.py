#
# Nintendo Switch firmware parsing for provisioner.py: keys, NCA (header,
# sections, PFS0, RomFS), CNMT, the ncm content meta database (imkvdb) and
# the BOOT0/BOOT1/BCPKG2 images built from the BootImagePackage titles.
#
# This work is licensed under the terms of the GNU GPL, version 2 or
# later.  See the COPYING file in the top-level directory.
#
# Behaviour follows EmmcHaccGen (MIT, SuchMemeManySkill), with its imkvdb
# quirks fixed: all content records are emitted, sizes are 48 bit and the
# extended header is copied as-is.

import hashlib
import os
import struct

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
except ImportError:  # pragma: no cover
    raise SystemExit("provisioner: the python3 'cryptography' module is required")

MEDIA_UNIT = 0x200

TID_SYSTEM_VERSION = 0x0100000000000809
TID_BOOT_IMAGE_PACKAGE = 0x0100000000000819
TID_BOOT_IMAGE_PACKAGE_SAFE = 0x010000000000081A
TID_BOOT_IMAGE_PACKAGE_EXFAT = 0x010000000000081B
TID_BOOT_IMAGE_PACKAGE_EXFAT_SAFE = 0x010000000000081C

# NCA header content types.
CONTENT_TYPE_META = 1
CONTENT_TYPE_DATA = 4
# ncm::ContentType, used in content meta records.
NCM_CONTENT_TYPE_META = 0

BCPKG2_SIZE = 0x800000
BOOT_CONFIG = (b"\x28\x52\x71\x5f" + bytes(12) + b"\xff" * 16).ljust(0x4000, b"\0")


def aes_ecb_decrypt(key, data):
    d = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    return d.update(data) + d.finalize()


def aes_ctr(key, iv, data):
    d = Cipher(algorithms.AES(key), modes.CTR(iv)).decryptor()
    return d.update(data) + d.finalize()


def aes_xts_decrypt(key, sector, data):
    d = Cipher(algorithms.AES(key), modes.XTS(sector.to_bytes(16, "big"))).decryptor()
    return d.update(data) + d.finalize()


# Public key derivation sources (not keys themselves); a keys file may
# override them.
KEY_SOURCES = {
    "aes_kek_generation_source": "4d870986c45d20722fba1053da92e8a9",
    "aes_key_generation_source": "89615ee05c31b6805fe58f3da24f7aa8",
    "header_kek_source": "1f12913a4acbf00d4cde3af6d523882a",
    "header_key_source": "5a3ed84fdec0d82631f7e25d197bf5d01c9b7bfaf628183d71f64d73f150b9d2",
    "key_area_key_application_source": "7f59971e629f36a13098066f2144c30d",
    "key_area_key_ocean_source": "327d36085ad1758dab4e6fbaa555d882",
    "key_area_key_system_source": "8745f1bba6be79647d048ba67b5fda4a",
    "save_mac_kek_source": "d89c236ec9124e43c82b038743f9cf1b",
    "save_mac_key_source": "e4cd3d4ad50f742845a487e5a063ea1f",
}


def generate_kek(key, src, kek_seed, key_seed=None):
    """LibHac KeyDerivation.GenerateKek."""
    src_kek = aes_ecb_decrypt(aes_ecb_decrypt(key, kek_seed), src)
    return aes_ecb_decrypt(src_kek, key_seed) if key_seed else src_kek


class Keys:
    """A keys file (hactool/Lockpick format), deriving what it lacks.

    Needed from the file: master_key_00..NN (NCA crypto, header key) and
    device_key (save MAC key), unless the derived keys are present.
    """
    KAEK_KINDS = ("application", "ocean", "system")

    def __init__(self, paths):
        """@paths: one keys file or a list; later files override earlier ones."""
        paths = [paths] if isinstance(paths, str) else list(paths)
        self.path = ", ".join(paths)
        self.keys = {k: bytes.fromhex(v) for k, v in KEY_SOURCES.items()}
        for path in paths:
            with open(path) as f:
                for line in f:
                    name, sep, value = line.split("#", 1)[0].partition("=")
                    if sep:
                        try:
                            self.keys[name.strip().lower()] = bytes.fromhex(value.strip())
                        except ValueError:
                            pass

    def __getitem__(self, name):
        if name not in self.keys:
            derive = getattr(self, f"_derive_{name}", None)
            if derive is None:
                raise SystemExit(f"provisioner: {name} missing from {self.path}")
            self.keys[name] = derive()
        return self.keys[name]

    def _derive_header_key(self):
        kek = generate_kek(self["master_key_00"], self["header_kek_source"],
                           self["aes_kek_generation_source"], self["aes_key_generation_source"])
        return aes_ecb_decrypt(kek, self["header_key_source"])

    def _derive_save_mac_key(self):
        kek = generate_kek(self["device_key"], self["save_mac_kek_source"],
                           self["aes_kek_generation_source"])
        return aes_ecb_decrypt(kek, self["save_mac_key_source"])

    def key_area_key(self, index, generation):
        kind = self.KAEK_KINDS[index]
        name = f"key_area_key_{kind}_{generation:02x}"
        if name not in self.keys:
            self.keys[name] = generate_kek(self[f"master_key_{generation:02x}"],
                                           self[f"key_area_key_{kind}_source"],
                                           self["aes_kek_generation_source"],
                                           self["aes_key_generation_source"])
        return self.keys[name]


class Nca:
    def __init__(self, path, keys):
        self.path = path
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            raw = f.read(0xC00)
        hdr = b"".join(aes_xts_decrypt(keys["header_key"], i, raw[i * 0x200:(i + 1) * 0x200])
                       for i in range(6))
        if hdr[0x200:0x204] != b"NCA3":
            raise SystemExit(f"provisioner: {path} is not an NCA3 (wrong header_key?)")
        self.hdr = hdr
        self.content_type = hdr[0x205]
        self.size, self.title_id = struct.unpack_from("<QQ", hdr, 0x208)
        if any(hdr[0x230:0x240]):
            raise SystemExit(f"provisioner: {path} uses a title key, not a system NCA")
        generation = max(hdr[0x206], hdr[0x220])
        generation = generation - 1 if generation else 0
        kaek = keys.key_area_key(hdr[0x207], generation)
        self.key_area = aes_ecb_decrypt(kaek, hdr[0x300:0x340])
        self._cnmt = None

    def section(self, index):
        start, end = struct.unpack_from("<II", self.hdr, 0x240 + index * 0x10)
        fs = self.hdr[0x400 + index * 0x200:0x600 + index * 0x200]
        with open(self.path, "rb") as f:
            f.seek(start * MEDIA_UNIT)
            data = f.read((end - start) * MEDIA_UNIT)
        crypt = fs[4]
        if crypt == 1:
            pass
        elif crypt == 3:
            upper = struct.unpack_from("<Q", fs, 0x140)[0]
            iv = struct.pack(">QQ", upper, start * MEDIA_UNIT >> 4)
            data = aes_ctr(self.key_area[0x20:0x30], iv, data)
        else:
            raise SystemExit(f"provisioner: {self.path}: unsupported section crypto {crypt}")
        return fs, data

    def files(self):
        """Return {path: bytes} of the files in section 0 (PFS0 or RomFS)."""
        fs, data = self.section(0)
        fs_type, hash_type = fs[2], fs[3]
        if fs_type == 1 and hash_type == 2:
            off = struct.unpack_from("<Q", fs, 0x8 + 0x28 + 0x10)[0]  # layer 1 region
            return parse_pfs0(data[off:])
        if fs_type == 0 and hash_type == 3:
            off = struct.unpack_from("<Q", fs, 0x8 + 0x10 + 5 * 0x18)[0]  # IVFC level 6
            return parse_romfs(data[off:])
        raise SystemExit(f"provisioner: {self.path}: unsupported fs {fs_type}/{hash_type}")

    @property
    def cnmt(self):
        if self._cnmt is None:
            cnmts = [v for k, v in self.files().items() if k.endswith(".cnmt")]
            if len(cnmts) != 1:
                raise SystemExit(f"provisioner: {self.path}: expected one .cnmt")
            self._cnmt = Cnmt(cnmts[0])
        return self._cnmt


def parse_pfs0(d):
    if d[:4] != b"PFS0":
        raise SystemExit("provisioner: bad PFS0")
    count, strsize = struct.unpack_from("<II", d, 4)
    strtab = 0x10 + count * 0x18
    base = strtab + strsize
    out = {}
    for i in range(count):
        off, size, name_off = struct.unpack_from("<QQI", d, 0x10 + i * 0x18)
        name = d[strtab + name_off:d.index(b"\0", strtab + name_off)].decode()
        out[name] = d[base + off:base + off + size]
    return out


def parse_romfs(d):
    (_, _, _, dir_off, _, _, _, file_off, _, data_off) = struct.unpack_from("<10Q", d, 0)
    out = {}

    def walk_dir(off, prefix):
        _, _, child_dir, child_file, _, nlen = struct.unpack_from("<6I", d, dir_off + off)
        name = d[dir_off + off + 0x18:dir_off + off + 0x18 + nlen].decode()
        path = f"{prefix}{name}/" if off else "/"
        f = child_file
        while f != 0xFFFFFFFF:
            _, sibling, foff, fsize, _, fnlen = struct.unpack_from("<IIQQII", d, file_off + f)
            fname = d[file_off + f + 0x20:file_off + f + 0x20 + fnlen].decode()
            out[path + fname] = d[data_off + foff:data_off + foff + fsize]
            f = sibling
        c = child_dir
        while c != 0xFFFFFFFF:
            walk_dir(c, path)
            c = struct.unpack_from("<I", d, dir_off + c + 4)[0]

    walk_dir(0, "")
    return out


class Cnmt:
    def __init__(self, raw):
        (self.title_id, self.version, self.type, ext_size, content_count, meta_count,
         self.attributes) = struct.unpack_from("<QIBxHHHB", raw, 0)
        off = 0x20
        self.ext_header = raw[off:off + ext_size]
        off += ext_size
        self.contents = [raw[off + i * 0x38:off + (i + 1) * 0x38] for i in range(content_count)]
        off += content_count * 0x38
        self.metas = [raw[off + i * 0x10:off + (i + 1) * 0x10] for i in range(meta_count)]
        off += meta_count * 0x10
        # SystemUpdate and similar types store their extended data size first.
        ext_data_size = struct.unpack_from("<I", self.ext_header)[0] if ext_size >= 4 and \
            self.type in (0x03,) else 0
        self.ext_data = raw[off:off + ext_data_size]


class Firmware:
    def __init__(self, path, keys):
        self.path = path
        self.ncas = []
        for name in sorted(os.listdir(path)):
            if not name.endswith(".nca"):
                continue
            full = os.path.join(path, name)
            if os.path.isdir(full):
                full = os.path.join(full, "00")
            self.ncas.append(Nca(full, keys))
            self.ncas[-1].name = name
        self.by_title = {}
        for nca in self.ncas:
            self.by_title.setdefault(nca.title_id, []).append(nca)
        meta = self.find(TID_SYSTEM_VERSION, CONTENT_TYPE_META)
        if meta is None:
            raise SystemExit("provisioner: SystemVersion (0100000000000809) not found")
        v = meta.cnmt.version
        self.version = (v >> 26, (v >> 20) & 0x3F, (v >> 16) & 0xF)

    def find(self, title_id, content_type):
        for nca in self.by_title.get(title_id, []):
            if nca.content_type == content_type:
                return nca
        return None

    def has_exfat(self):
        return self.find(TID_BOOT_IMAGE_PACKAGE_EXFAT, CONTENT_TYPE_DATA) is not None

    def verify_names(self):
        bad = []
        for nca in self.ncas:
            h = hashlib.sha256()
            with open(nca.path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest()[:32] != nca.name[:32]:
                bad.append(nca.name)
        return bad

    def system_files(self):
        """(name in SYSTEM/Contents/registered, source path) for every NCA."""
        return [(nca.name.replace(".cnmt.nca", ".nca"), nca.path) for nca in self.ncas]

    # -- ncm content meta database ------------------------------------------

    def imkvdb(self, exfat):
        skip = set() if exfat else {TID_BOOT_IMAGE_PACKAGE_EXFAT, TID_BOOT_IMAGE_PACKAGE_EXFAT_SAFE}
        entries = []
        for tid in sorted(self.by_title):
            if tid in skip:
                continue
            meta = self.find(tid, CONTENT_TYPE_META)
            if meta is None:
                continue
            c = meta.cnmt
            key = struct.pack("<QIB3x", c.title_id, c.version, c.type)
            meta_info = bytes.fromhex(meta.name[:32]) + meta.size.to_bytes(6, "little") + \
                bytes([NCM_CONTENT_TYPE_META, 0])
            value = struct.pack("<HHHBx", len(c.ext_header), len(c.contents) + 1,
                                len(c.metas), c.attributes)
            value += c.ext_header + meta_info
            value += b"".join(rec[0x20:0x38] for rec in c.contents)  # drop the hash
            value += b"".join(c.metas) + c.ext_data
            entries.append(imen(key, value))
        return imkv(entries)

    # -- boot partitions ------------------------------------------------------

    def boot_images(self, exfat, mariko):
        normal_tid, safe_tid = ((TID_BOOT_IMAGE_PACKAGE_EXFAT, TID_BOOT_IMAGE_PACKAGE_EXFAT_SAFE)
                                if exfat else (TID_BOOT_IMAGE_PACKAGE, TID_BOOT_IMAGE_PACKAGE_SAFE))
        normal = self.find(normal_tid, CONTENT_TYPE_DATA)
        safe = self.find(safe_tid, CONTENT_TYPE_DATA)
        normal, safe = normal or safe, safe or normal
        if normal is None:
            raise SystemExit("provisioner: no BootImagePackage in the firmware")
        prefix = "/a/" if mariko else "/nx/"

        def extract(nca):
            files = nca.files()
            try:
                return files[prefix + "bct"], files[prefix + "package1"], files["/nx/package2"]
            except KeyError as e:
                raise SystemExit(f"provisioner: {nca.name} has no {e.args[0]}")

        n_bct, n_pkg1, n_pkg2 = extract(normal)
        s_bct, s_pkg1, s_pkg2 = extract(safe)
        boot0 = b"".join(b.ljust(0x4000, b"\0") for b in (n_bct, s_bct, n_bct, s_bct))
        boot0 = boot0.ljust(0x100000, b"\0") + n_pkg1.ljust(0x40000, b"\0") + \
            n_pkg1.ljust(0x40000, b"\0")
        boot1 = s_pkg1.ljust(0x40000, b"\0") + s_pkg1.ljust(0x40000, b"\0")
        bcpkg2_normal = BOOT_CONFIG + n_pkg2
        bcpkg2_safe = BOOT_CONFIG + s_pkg2
        for b in (bcpkg2_normal, bcpkg2_safe):
            if len(b) > BCPKG2_SIZE:
                raise SystemExit("provisioner: package2 does not fit in BCPKG2")
        return boot0, boot1, bcpkg2_normal, bcpkg2_safe


def imen(key, value):
    return b"IMEN" + struct.pack("<II", len(key), len(value)) + key + value


def imkv(entries):
    return b"IMKV" + struct.pack("<II", 0, len(entries)) + b"".join(entries)
