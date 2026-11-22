#!/usr/bin/env python3
#
# Nintendo Switch eMMC image tool for the tegrax1 machine.
#
# This work is licensed under the terms of the GNU GPL, version 2 or
# later.  See the COPYING file in the top-level directory.
#
# The eMMC model (hw/sd/sd.c) takes a single image laid out as
# BOOT0 (4 MiB) || BOOT1 (4 MiB) || USER, where USER is what hekate dumps
# as rawnand.bin.  This tool converts between that layout and hekate-style
# dumps, and between encrypted and plaintext BIS partitions, by driving
# qemu-img with the raw (offset/size windows) and nxbis (BIS crypto)
# drivers.  Any format qemu-img supports (raw, qcow2, ...) can be used.

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile

BOOT_SIZE = 4 << 20
USER_OFFSET = 2 * BOOT_SIZE
SECTOR = 512
# Protective MBR, GPT header and a 128 entry partition array.
GPT_SIZE = 34 * SECTOR

BIS_KEYS = {"PRODINFO": 0, "PRODINFOF": 0, "SAFE": 1, "SYSTEM": 2, "USER": 3}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_QEMU_IMG = os.path.join(SCRIPT_DIR, "..", "build", "qemu-img")


def die(msg):
    print(f"flashtool: {msg}", file=sys.stderr)
    sys.exit(1)


def opts(d, prefix=""):
    """Flatten a nested dict into a QEMU -image-opts string."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(opts(v, f"{prefix}{k}."))
        else:
            out.append(f"{prefix}{k}={str(v).replace(',', ',,')}")
    return ",".join(out)


def blk(path, fmt):
    return {"driver": fmt, "file": {"driver": "file", "filename": os.path.abspath(path)}}


def window(child, offset, size):
    return {"driver": "raw", "offset": offset, "size": size, "file": child}


class Tool:
    def __init__(self, args):
        self.qemu_img = args.qemu_img
        if not os.path.isfile(self.qemu_img):
            die(f"qemu-img not found at {self.qemu_img} (use --qemu-img)")
        self.keyfile = os.path.expanduser(args.keys)
        self.progress = sys.stderr.isatty() and not getattr(args, "quiet", False)
        self._keys = None

    # -- qemu-img plumbing --------------------------------------------------

    def run(self, *args, progress=False, capture=False):
        cmd = [self.qemu_img, *args]
        if progress and self.progress:
            cmd.insert(2, "-p")
        r = subprocess.run(cmd, capture_output=capture, text=True)
        if r.returncode:
            if capture:
                sys.stderr.write(r.stdout + r.stderr)
            die(f"qemu-img {args[0]} failed")
        return r.stdout if capture else None

    def secrets(self):
        if self._keys is None:
            self._keys = self.load_bis_keys()
        return [a for i, k in enumerate(self._keys)
                for a in ("--object",
                          f"secret,id=bis{i},format=base64,data={base64.b64encode(k).decode()}")]

    def load_bis_keys(self):
        if not os.path.isfile(self.keyfile):
            die(f"keys file {self.keyfile} not found (use --keys)")
        found = {}
        with open(self.keyfile) as f:
            for line in f:
                name, sep, value = line.split("#", 1)[0].partition("=")
                if sep:
                    found[name.strip().lower()] = value.strip()
        keys = []
        for i in range(4):
            name = f"bis_key_{i:02}"
            if name not in found:
                die(f"{name} missing from {self.keyfile}")
            key = bytes.fromhex(found[name])
            if len(key) != 32:
                die(f"{name} in {self.keyfile} is not 32 bytes")
            keys.append(key)
        return keys

    def nxbis(self, child):
        d = {"driver": "nxbis", "user-offset": USER_OFFSET, "file": child}
        for i in range(4):
            d[f"bis-key{i}-secret"] = f"bis{i}"
        return d

    def info_json(self, path):
        return json.loads(self.run("info", "--output=json", path, capture=True))

    def fmt_of(self, path, fmt=None):
        return fmt or self.info_json(path)["format"]

    def copy(self, src, dst, crypto=False):
        """Copy between two image-opts dicts of equal size; dst must exist."""
        extra = self.secrets() if crypto else []
        self.run("convert", "-n", *extra, "--image-opts", opts(src),
                 "--target-image-opts", opts(dst), progress=True)

    def export(self, src, out, out_fmt, crypto=False):
        """Write image-opts dict @src to a new image file."""
        extra = self.secrets() if crypto else []
        self.run("convert", *extra, "--image-opts", opts(src), "-O", out_fmt, out,
                 progress=True)

    def read(self, src, offset, size, crypto=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "chunk")
            extra = self.secrets() if crypto else []
            self.run("convert", *extra, "--image-opts",
                     opts(window(src, offset, size)), "-O", "raw", out)
            with open(out, "rb") as f:
                return f.read()

    def create(self, path, fmt, size):
        if os.path.exists(path):
            die(f"{path} already exists")
        self.run("create", "-q", "-f", fmt, path, str(size))

    # -- GPT ----------------------------------------------------------------

    def partitions(self, src, user_offset=USER_OFFSET):
        gpt = self.read(src, user_offset, GPT_SIZE)
        hdr = gpt[SECTOR:2 * SECTOR]
        if hdr[:8] != b"EFI PART":
            return None
        entries_lba, count, entry_size = struct.unpack_from("<QII", hdr, 0x48)
        start = entries_lba * SECTOR
        array = gpt[start:start + count * entry_size]
        if len(array) < count * entry_size:
            array = self.read(src, user_offset + start, count * entry_size)
        parts = []
        for i in range(count):
            e = array[i * entry_size:(i + 1) * entry_size]
            if not any(e[:16]):
                continue
            first, last = struct.unpack_from("<QQ", e, 0x20)
            name = e[0x38:0x80].decode("utf-16-le").split("\0")[0]
            parts.append((name, user_offset + first * SECTOR, (last - first + 1) * SECTOR))
        return sorted(parts, key=lambda p: p[1])

    def check_plaintext(self, src, parts, crypto=False):
        """Return {name: True/False} for BIS partitions with a recognizable header."""
        state = {}
        for name, off, size in parts:
            if name not in BIS_KEYS:
                continue
            head = self.read(src, off, SECTOR, crypto)
            if name == "PRODINFO":
                state[name] = head[:4] == b"CAL0"
            else:
                state[name] = head[510:512] == b"\x55\xaa"
        return state


# -- commands ---------------------------------------------------------------

def out_format(path, fmt):
    if fmt:
        return fmt
    return "qcow2" if path.endswith(".qcow2") else "raw"


def cmd_info(t, a):
    info = t.info_json(a.image)
    size = info["virtual-size"]
    src = blk(a.image, info["format"])
    print(f"{a.image}: {info['format']}, {size} bytes ({size / (1 << 30):.2f} GiB)")
    if size < USER_OFFSET + GPT_SIZE:
        print("  too small to contain BOOT0/BOOT1 and a GPT")
        return
    print(f"  BOOT0  0x{0:010x}  0x{BOOT_SIZE:x}\n  BOOT1  0x{BOOT_SIZE:010x}  0x{BOOT_SIZE:x}")
    parts = t.partitions(src)
    if parts is None:
        print(f"  no GPT at 0x{USER_OFFSET + SECTOR:x}")
        return
    plain = t.check_plaintext(src, parts)
    for name, off, psize in parts:
        key = BIS_KEYS.get(name)
        if key is None:
            state = "not encrypted on hardware"
        else:
            state = f"bis_key_{key:02}, " + ("plaintext" if plain[name] else "encrypted (or empty)")
        print(f"  {name:<24} 0x{off:010x}  0x{psize:010x}  {state}")


def cmd_combine(t, a):
    for p in (a.boot0, a.boot1):
        if os.path.getsize(p) != BOOT_SIZE:
            die(f"{p} is not {BOOT_SIZE} bytes")
    users = [(p, os.path.getsize(p)) for p in a.rawnand]
    for p, s in users:
        if s % SECTOR:
            die(f"{p} size is not a multiple of {SECTOR}")
    total = USER_OFFSET + sum(s for _, s in users)
    fmt = out_format(a.output, a.format)
    t.create(a.output, fmt, total)
    out = blk(a.output, fmt)

    t.copy(window(blk(a.boot0, "raw"), 0, BOOT_SIZE), window(out, 0, BOOT_SIZE))
    t.copy(window(blk(a.boot1, "raw"), 0, BOOT_SIZE), window(out, BOOT_SIZE, BOOT_SIZE))
    if a.decrypt:
        # nxbis locates the partitions from the (always plaintext) GPT, so it
        # has to be in place before the rest is written through nxbis.
        t.copy(window(blk(users[0][0], "raw"), 0, GPT_SIZE), window(out, USER_OFFSET, GPT_SIZE))
        out = t.nxbis(out)
    off = USER_OFFSET
    for p, s in users:
        t.copy(window(blk(p, "raw"), 0, s), window(out, off, s), crypto=a.decrypt)
        off += s
    if a.decrypt:
        verify_decrypted(t, a.output, fmt)


def cmd_split(t, a):
    info = t.info_json(a.image)
    size = info["virtual-size"]
    if size <= USER_OFFSET:
        die(f"{a.image} is too small to contain BOOT0/BOOT1")
    src = blk(a.image, info["format"])
    if a.encrypt:
        src = t.nxbis(src)
    os.makedirs(a.output, exist_ok=True)
    pieces = [("BOOT0", 0, BOOT_SIZE), ("BOOT1", BOOT_SIZE, BOOT_SIZE),
              ("rawnand.bin", USER_OFFSET, size - USER_OFFSET)]
    for name, off, psize in pieces:
        path = os.path.join(a.output, name)
        if os.path.exists(path):
            die(f"{path} already exists")
        t.export(window(src, off, psize), path, "raw", crypto=a.encrypt)


def cmd_convert(t, a):
    info = t.info_json(a.input)
    size = info["virtual-size"]
    src = blk(a.input, info["format"])
    fmt = out_format(a.output, a.format)
    if a.decrypt:
        t.create(a.output, fmt, size)
        out = blk(a.output, fmt)
        head = USER_OFFSET + GPT_SIZE
        t.copy(window(src, 0, head), window(out, 0, head))
        t.copy(src, t.nxbis(out), crypto=True)
        verify_decrypted(t, a.output, fmt)
    elif a.encrypt:
        if os.path.exists(a.output):
            die(f"{a.output} already exists")
        t.export(t.nxbis(src), a.output, fmt, crypto=True)
    else:
        if os.path.exists(a.output):
            die(f"{a.output} already exists")
        t.export(src, a.output, fmt)


def cmd_extract(t, a):
    info = t.info_json(a.image)
    src = blk(a.image, info["format"])
    parts = t.partitions(src)
    if parts is None:
        die(f"no GPT in {a.image}")
    match = [p for p in parts if p[0].lower() == a.partition.lower()]
    if not match:
        die(f"no partition '{a.partition}', have: {', '.join(p[0] for p in parts)}")
    _, off, size = match[0]
    if a.encrypt:
        src = t.nxbis(src)
    if os.path.exists(a.output):
        die(f"{a.output} already exists")
    t.export(window(src, off, size), a.output, out_format(a.output, a.format), crypto=a.encrypt)


def verify_decrypted(t, path, fmt):
    src = blk(path, fmt)
    parts = t.partitions(src)
    bad = [n for n, ok in t.check_plaintext(src, parts or []).items() if not ok]
    if bad:
        print(f"flashtool: warning: {', '.join(bad)} do not look decrypted; "
              "wrong BIS keys or the dump was already plaintext?", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Nintendo Switch eMMC image tool for tegrax1.")
    ap.add_argument("--qemu-img", default=os.environ.get("QEMU_IMG", DEFAULT_QEMU_IMG),
                    help="qemu-img binary (default: build/qemu-img, or $QEMU_IMG)")
    ap.add_argument("--keys", default="~/.switch/prod.keys",
                    help="keys file with bis_key_00..03 (default: ~/.switch/prod.keys)")
    ap.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="show layout, partitions and their encryption state")
    p.add_argument("image")
    p.set_defaults(fn=cmd_info)

    p = sub.add_parser("combine", help="build an eMMC image from BOOT0, BOOT1 and rawnand.bin")
    p.add_argument("boot0")
    p.add_argument("boot1")
    p.add_argument("rawnand", nargs="+", help="rawnand.bin, or its split parts in order")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-O", "--format", help="output format (default: from extension)")
    p.add_argument("--decrypt", action="store_true", help="store BIS partitions decrypted")
    p.set_defaults(fn=cmd_combine)

    p = sub.add_parser("split", help="write BOOT0, BOOT1 and rawnand.bin from an eMMC image")
    p.add_argument("image")
    p.add_argument("-o", "--output", required=True, help="output directory")
    p.add_argument("--encrypt", action="store_true",
                   help="encrypt BIS partitions of a plaintext image (e.g. to flash it back)")
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("convert", help="convert an eMMC image (format and/or BIS encryption)")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("-O", "--format", help="output format (default: from extension)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--decrypt", action="store_true", help="encrypted input -> plaintext output")
    g.add_argument("--encrypt", action="store_true", help="plaintext input -> encrypted output")
    p.set_defaults(fn=cmd_convert)

    p = sub.add_parser("extract", help="extract one GPT partition (e.g. SYSTEM) to a file")
    p.add_argument("image")
    p.add_argument("partition")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-O", "--format", help="output format (default: from extension)")
    p.add_argument("--encrypt", action="store_true",
                   help="extract the encrypted form of a partition from a plaintext image")
    p.set_defaults(fn=cmd_extract)

    a = ap.parse_args()
    a.fn(Tool(a), a)


if __name__ == "__main__":
    main()
