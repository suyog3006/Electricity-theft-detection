"""Download and extract the SGCC electricity-theft dataset (Zheng et al., 2018).

Source: https://github.com/henryRDlab/ElectricityTheftDetection (original release by the
paper's authors). The CSV is shipped as a three-part split ZIP archive
(data.z01, data.z02, data.zip). Windows' built-in unzip cannot read split archives, so this
script reassembles the parts and inflates the single member with the standard library only.

Usage:
    python scripts/download_data.py            # download (if needed) + extract
    python scripts/download_data.py --verify   # only verify checksums of existing parts

Output: data/raw/data.csv  (git-ignored)
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

# Pinned commit of the original repository, so the bytes cannot change underneath us.
COMMIT = "8db682e65422d24689a61bd044eab7235121c5df"
BASE_URL = f"https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/{COMMIT}"

# Split-archive order: first disk .z01, then .z02, final disk .zip (holds the central directory).
PARTS = ["data.z01", "data.z02", "data.zip"]
SHA256 = {  # recorded on 2026-12-12 from the pinned commit above
    "data.z01": "c324df53c88358a50aa23fd843b1e15af06e7a20b72d901a98d957c304a52b67",
    "data.z02": "34a30c8eea0fdfa77d58e15cd01c5593ea354ead4cc408a1b87364f6c46d4ed7",
    "data.zip": "1e06ad5f5e13f56f2a72bea304864d259e060d6ad95b3b030a4ad050d8df82d4",
}

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PARTS_DIR = RAW_DIR / "sgcc_parts"
OUT_CSV = RAW_DIR / "data.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    for name in PARTS:
        dest = PARTS_DIR / name
        if dest.exists():
            print(f"[skip] {name} already present")
            continue
        url = f"{BASE_URL}/{name}"
        print(f"[get ] {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def verify() -> bool:
    ok = True
    for name in PARTS:
        p = PARTS_DIR / name
        if not p.exists():
            print(f"[miss] {name}")
            ok = False
            continue
        digest = sha256(p)
        expected = SHA256[name]
        status = "ok" if expected in (None, digest) else "MISMATCH"
        if status == "MISMATCH":
            ok = False
        print(f"[{status:4s}] {name} {p.stat().st_size:>10d} bytes sha256={digest}")
    return ok


def _find_eocd(buf: bytes) -> int:
    idx = buf.rfind(b"PK\x05\x06")
    if idx < 0:
        raise ValueError("End-of-central-directory record not found in last part")
    return idx


def extract() -> None:
    """Reassemble the split archive and inflate its (single) member to data/raw/data.csv."""
    disks = [(PARTS_DIR / n).read_bytes() for n in PARTS]
    disk_starts = [0]
    for d in disks[:-1]:
        disk_starts.append(disk_starts[-1] + len(d))
    blob = b"".join(disks)

    last = disks[-1]
    e = _find_eocd(last)
    (_, _disk_no, cd_disk, _n_here, n_total, cd_size, cd_off, _clen) = struct.unpack(
        "<IHHHHIIH", last[e:e + 22])
    cd_abs = disk_starts[cd_disk] + cd_off
    cd = blob[cd_abs:cd_abs + cd_size]

    members = []
    p = 0
    for _ in range(n_total):
        (sig, _vm, _vn, flags, method, _t, _d, crc, csize, usize, nlen, xlen, clen,
         disk_start, _ia, _ea, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        assert sig == 0x02014B50, "bad central directory entry"
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        # ZIP64 extra field (0x0001) if any 32-bit field is saturated
        if 0xFFFFFFFF in (csize, usize, lho):
            q = 0
            while q < len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + hlen]))
                    if usize == 0xFFFFFFFF:
                        usize = vals.pop(0)
                    if csize == 0xFFFFFFFF:
                        csize = vals.pop(0)
                    if lho == 0xFFFFFFFF:
                        lho = vals.pop(0)
                q += 4 + hlen
        members.append(dict(name=name, method=method, crc=crc, csize=csize, usize=usize,
                            disk=disk_start, lho=lho, flags=flags))
        p += 46 + nlen + xlen + clen

    files = [m for m in members if not m["name"].endswith("/")]
    print(f"archive members: {[m['name'] for m in files]}")
    if len(files) != 1:
        raise ValueError(f"expected exactly one data file in archive, found {len(files)}")
    m = files[0]
    lh_abs = disk_starts[m["disk"]] + m["lho"]
    sig, _v, _f, method, _t, _d, _crc, _cs, _us, nlen, xlen = struct.unpack(
        "<IHHHHHIIIHH", blob[lh_abs:lh_abs + 30])
    assert sig == 0x04034B50, "bad local file header"
    data_start = lh_abs + 30 + nlen + xlen
    comp = blob[data_start:data_start + m["csize"]]
    if method == 8:
        raw = zlib.decompressobj(-15).decompress(comp)
    elif method == 0:
        raw = comp
    else:
        raise ValueError(f"unsupported compression method {method}")
    if len(raw) != m["usize"] or (zlib.crc32(raw) & 0xFFFFFFFF) != m["crc"]:
        raise ValueError("size/CRC check failed after extraction")
    OUT_CSV.write_bytes(raw)
    print(f"[done] {OUT_CSV} ({len(raw):,} bytes, CRC32 verified)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="only verify checksums")
    args = ap.parse_args()
    if not args.verify:
        download()
    if not verify():
        print("checksum verification failed", file=sys.stderr)
        return 1
    if not args.verify:
        extract()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
