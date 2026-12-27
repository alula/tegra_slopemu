#!/usr/bin/env python3
#
# Launch qemu-system-aarch64 -machine tegrax1 from a TOML config file.
#
# This work is licensed under the terms of the GNU GPL, version 2 or
# later.  See the COPYING file in the top-level directory.
#
# See scripts/tegrax1-run.example.toml for the config format.

import argparse
import base64
import os
import shlex
import sys
import tomllib
from typing import NoReturn

# Named secrets other than the SE keyslots, by config key -> QEMU secret id.
TSEC_SECRETS = {
    "outdata": "tegra.tsec.outdata",
    "package1_key": "tegra.tsec.package1_key",
    "tsec_root_key": "tegra.tsec.tsec_root_key",
}


def die(msg) -> NoReturn:
    print(f"tegrax1-run: {msg}", file=sys.stderr)
    sys.exit(1)


def parse_keyfile(path):
    keys = {}
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            name, sep, value = line.partition("=")
            if not sep:
                die(f"{path}:{lineno}: expected 'name = hex'")
            keys[name.strip().lower()] = value.strip()
    return keys


def is_hex_key(s):
    return len(s) in (32, 64, 128) and all(c in "0123456789abcdefABCDEF" for c in s)


class Launcher:
    def __init__(self, cfg, base_dir):
        self.cfg = cfg
        self.base_dir = base_dir
        self.args = []
        # One keys file or a list of them; later files take precedence.
        keyfiles = cfg.get("keys", {}).get("file", [])
        self.keys = {}
        for keyfile in [keyfiles] if isinstance(keyfiles, str) else keyfiles:
            self.keys.update(parse_keyfile(self.path(keyfile)))

    def path(self, p):
        return os.path.join(self.base_dir, os.path.expanduser(p))

    def key(self, ref):
        """Resolve a key reference: a literal hex string or a keys-file name."""
        if is_hex_key(ref):
            return bytes.fromhex(ref)
        value = self.keys.get(ref.lower())
        if value is None:
            die(f"key '{ref}' not found in keys file and is not a hex literal")
        return bytes.fromhex(value)

    def secret_data(self, sid, data):
        b64 = base64.b64encode(data).decode()
        self.args += ["-object", f"secret,id={sid},format=base64,data={b64}"]

    def secret_file(self, sid, path):
        path = self.path(path)
        if not os.path.isfile(path):
            die(f"{sid}: no such file: {path}")
        self.args += ["-object", f"secret,id={sid},file={path}"]

    def drive(self, index, spec):
        if isinstance(spec, str):
            spec = {"file": spec}
        path = self.path(spec["file"])
        if not os.path.exists(path):
            die(f"drive {index}: no such file: {path}")
        fmt = spec.get("format") or ("qcow2" if path.endswith(".qcow2") else "raw")
        path = path.replace(",", ",,")
        bis_keys = spec.get("bis_keys")
        if bis_keys:
            # Plaintext image, BIS partitions encrypted on the fly by block/nxbis.c.
            if bis_keys is True:
                bis_keys = [f"bis_key_{i:02}" for i in range(4)]
            if len(bis_keys) != 4:
                die(f"drive {index}: bis_keys needs 4 entries (bis_key_00..03)")
            opts = f"if=sd,index={index},format=nxbis"
            for i, ref in enumerate(bis_keys):
                key = self.key(ref)
                if len(key) != 32:
                    die(f"drive {index}: BIS key '{ref}' must be 32 bytes")
                self.secret_data(f"nxbis{index}.key{i}", key)
                opts += f",bis-key{i}-secret=nxbis{index}.key{i}"
            if "user_offset" in spec:
                opts += f",user-offset={spec['user_offset']}"
            opts += f",file.driver={fmt},file.file.filename={path}"
        else:
            opts = f"if=sd,index={index},format={fmt},file={path}"
        if spec.get("snapshot"):
            opts += ",snapshot=on"
        self.args += ["-drive", opts]

    def build(self):
        cfg = self.cfg
        qemu = cfg.get("qemu", "qemu-system-aarch64")
        if os.sep in qemu:
            qemu = self.path(qemu)
        self.args = [qemu, "-machine", "tegrax1",
                     "-accel", cfg.get("accel", "tcg,thread=multi,asid-tlb-slots=16"),
                     "-m", cfg.get("memory", "4G")]

        for ev in cfg.get("trace", []):
            self.args += ["--trace", ev]
        if "log" in cfg:
            self.args += ["-D", self.path(cfg["log"])]
        if "gdb" in cfg:
            self.args += ["-gdb", cfg["gdb"]]
        if cfg.get("wait_for_gdb"):
            self.args.append("-S")
        if "display" in cfg:
            self.args += ["-display", cfg["display"]]
        if "display_rotate" in cfg:
            self.args += ["-global",
                          f"driver=tegra.dc,property=rotate,value={cfg['display_rotate']}"]
        if "dram" in cfg:
            self.args += ["-global", f"driver=tegra.emc,property=dram,value={cfg['dram']}"]
        gpu = cfg.get("gpu", {})
        if "gl" in gpu:
            self.args += ["-global",
                          f"driver=tegra.gpu,property=gl,value={'on' if gpu['gl'] else 'off'}"]
        if "egl_device" in gpu:
            self.args += ["-global",
                          f"driver=tegra.gpu,property=egl-device,value={gpu['egl_device']}"]
        if "shader_dump_dir" in gpu:
            self.args += ["-global", "driver=tegra.gpu,property=shader-dump-dir,"
                          f"value={self.path(gpu['shader_dump_dir'])}"]
        joycon = cfg.get("joycon", {})
        for side in ("left", "right"):
            if f"{side}_spi" in joycon:
                self.args += ["-machine",
                              f"joycon-{side}-spi={self.path(joycon[side + '_spi'])}"]
        # serial0 is UART-A. "vc" shows it as a tab of the graphical display.
        serial = cfg.get("serial", "vc")
        if serial == "stdio":
            self.args += ["-chardev", "stdio,id=char0", "-serial", "chardev:char0"]
        else:
            self.args += ["-serial", serial]

        fuses = cfg.get("fuses", {})
        if "cache" in fuses:
            self.secret_file("tegra.fuse.cache", fuses["cache"])
        if "array" in fuses:
            self.secret_file("tegra.fuse.array", fuses["array"])

        keys = cfg.get("keys", {})
        for slot, ref in keys.get("se_keyslots", {}).items():
            if not slot.isdigit() or not 0 <= int(slot) < 16:
                die(f"keys.se_keyslots: invalid keyslot '{slot}'")
            self.secret_data(f"se.aeskeyslot{int(slot)}", self.key(ref))
        for name, ref in keys.get("tsec", {}).items():
            if name not in TSEC_SECRETS:
                die(f"keys.tsec: unknown secret '{name}', expected one of {list(TSEC_SECRETS)}")
            self.secret_data(TSEC_SECRETS[name], self.key(ref))
        for kind in ("prod", "dev"):
            for idx, ref in keys.get(f"{kind}_fek", {}).items():
                self.secret_data(f"tegra.apb_misc.{kind}_fek{int(idx)}", self.key(ref))

        boot = cfg.get("boot", {})
        if "bios" in boot:
            self.args += ["-bios", self.path(boot["bios"])]
        if "bootloader" in boot:
            self.args += ["-bootloader", self.path(boot["bootloader"])]
        for ld in boot.get("loader", []):
            self.args += ["-device",
                          f"loader,addr={ld['addr']:#x},force-raw=true,file={self.path(ld['file'])}"]
        if "bpmp_reset_vector" in boot:
            self.args += ["-global",
                          f"driver=tegra.evp,property=cold-bpmp-reset-vector,value={boot['bpmp_reset_vector']:#x}"]

        storage = cfg.get("storage", {})
        if "sd" in storage:
            self.drive(0, storage["sd"])
        if "emmc" in storage:
            self.drive(3, storage["emmc"])

        self.args += cfg.get("extra_args", [])
        return self.args

def main():
    ap = argparse.ArgumentParser(description="Launch the tegrax1 machine from a TOML config.")
    ap.add_argument("config", help="TOML config file")
    ap.add_argument("--print", action="store_true",
                    help="print the QEMU command line instead of running it")
    ap.epilog = "Arguments after '--' are passed to QEMU."
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1:]
    opts = ap.parse_args(argv)

    with open(opts.config, "rb") as f:
        cfg = tomllib.load(f)

    args = Launcher(cfg, os.path.dirname(os.path.abspath(opts.config))).build()
    args += extra

    if opts.print:
        print(shlex.join(args))
        return
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
