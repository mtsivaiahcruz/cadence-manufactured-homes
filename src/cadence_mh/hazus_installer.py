"""Unpack the files inside FEMA's Hazus installer without running it.

The Hazus damage functions ship in the Hazus program databases, which are inside
the Hazus installer (setup.7.0.exe). The installer won't run without ArcGIS Pro,
and its own unpack option (/extract_all) fails with error 1152 on some machines.
So this reads the installer directly.

setup.7.0.exe is an InstallShield launcher with its payload appended after the
program: a header starting "ISSetupStream", then each file's name and data. Each
file's data is scrambled with a key made from its own name and then
zlib-compressed. Unscrambling is, in 1,024-byte blocks: swap the two halves of
each byte, XOR it with the key byte, and flip all its bits.

From the repo folder, with setup.7.0.exe in data/raw/hazus/:

    python -m cadence_mh.hazus_installer extract

That writes the installer's files, including Hazus Pro.msi, to
data/raw/hazus/app/. Then unpack the .msi with Windows' own administrative
install, which copies its files out without installing anything:

    msiexec /a "data\\raw\\hazus\\app\\Hazus Pro.msi" /qb TARGETDIR="<full path>\\data\\raw\\hazus\\app\\files"

The program database the damage functions are in, syHazus_Primary.mdf, is one
more layer down: CommonAppData/HazusPro/syHazus_data.exe in those files is a
7-Zip self-extracting archive holding it, compressed with LZMA2. Unpack it with

    python -m cadence_mh.hazus_installer database

which writes data/raw/hazus/app/syHazus_Primary.mdf (about 3.4 GB) and checks
it against the archive's checksum.
"""

from __future__ import annotations

import argparse
import lzma
import mmap
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

INSTALLER = Path("data") / "raw" / "hazus" / "setup.7.0.exe"
OUT_DIR = Path("data") / "raw" / "hazus" / "app"
DATABASE_ARCHIVE = OUT_DIR / "files" / "CommonAppData" / "HazusPro" / "syHazus_data.exe"
SEVEN_ZIP_SIGNATURE = b"7z\xbc\xaf\x27\x1c"
LZMA2_CODER = b"\x21\x21\x01"  # coder flags (one-byte id, has properties), id 0x21, one property byte
SIGNATURE = b"ISSetupStream\x00"
STREAM_HEADER_SIZE = 46  # signature, file count, type, and reserved bytes
FILE_HEADER_SIZE = 48  # name length, flags, file length, launcher flag, and timestamps
KEY_MAGIC = np.array([0x13, 0x35, 0x86, 0x07], np.uint8)
BLOCK = 1024
CHUNK = 8 * 1024 * 1024  # read in multiples of BLOCK


@dataclass(frozen=True)
class PackedFile:
    name: str
    flags: int
    offset: int
    length: int


def payload_start(data: bytes) -> int:
    """Where the appended payload starts: the end of the program's last section."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\x00\x00":
        raise ValueError("Not a Windows program")
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    table = pe + 24 + optional_size
    end = 0
    for k in range(sections):
        size, pointer = struct.unpack_from("<II", data, table + 40 * k + 16)
        end = max(end, pointer + size)
    return end


def list_files(data: bytes, start: Optional[int] = None) -> List[PackedFile]:
    position = payload_start(data) if start is None else start
    if data[position:position + len(SIGNATURE)] != SIGNATURE:
        raise ValueError("No InstallShield payload where expected")
    count = struct.unpack_from("<H", data, position + len(SIGNATURE))[0]
    position += STREAM_HEADER_SIZE
    files = []
    for _ in range(count):
        name_length, flags = struct.unpack_from("<II", data, position)
        length = struct.unpack_from("<I", data, position + 10)[0]
        position += FILE_HEADER_SIZE
        name = bytes(data[position:position + name_length]).decode("utf-16-le").rstrip("\x00")
        position += name_length
        if position + length > len(data):
            raise ValueError(f"{name} runs past the end of the installer")
        files.append(PackedFile(name, flags, position, length))
        position += length
    return files


def key_block(name: str) -> np.ndarray:
    """The 1,024-byte key for a file, made from its name."""
    seed = np.frombuffer(name.encode("latin-1"), np.uint8)
    key = seed ^ KEY_MAGIC[np.arange(len(seed)) % 4]
    return key[np.arange(BLOCK) % len(key)]


def unscramble(raw: bytes, key: np.ndarray) -> bytes:
    """Undo the scramble on data that starts at a 1,024-byte block boundary."""
    values = np.frombuffer(raw, np.uint8)
    keys = np.tile(key, (len(values) + BLOCK - 1) // BLOCK)[:len(values)]
    swapped = ((values << 4) | (values >> 4)).astype(np.uint8)
    return np.invert(keys ^ swapped).tobytes()


def scramble(plain: bytes, key: np.ndarray) -> bytes:
    """The installer's scramble, for tests."""
    values = np.frombuffer(plain, np.uint8)
    keys = np.tile(key, (len(values) + BLOCK - 1) // BLOCK)[:len(values)]
    mixed = np.invert(values) ^ keys
    return ((mixed >> 4) | (mixed << 4)).astype(np.uint8).tobytes()


def extract_file(data: bytes, packed: PackedFile, target: Path) -> int:
    """Unscramble and decompress one file to `target`. Returns its size."""
    key = key_block(packed.name)
    inflate = zlib.decompressobj()
    written = 0
    with open(target, "wb") as sink:
        for start in range(0, packed.length, CHUNK):
            raw = data[packed.offset + start:packed.offset + min(start + CHUNK, packed.length)]
            chunk = inflate.decompress(unscramble(raw, key))
            sink.write(chunk)
            written += len(chunk)
        tail = inflate.flush()
        sink.write(tail)
        written += len(tail)
    if not inflate.eof:
        raise ValueError(f"{packed.name} ended before its compressed data did")
    return written


def extract(installer: Path = INSTALLER, out_dir: Path = OUT_DIR) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with open(installer, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for packed in list_files(data):
            target = out_dir / packed.name
            print(f"{packed.name}: {packed.length / 1e6:,.1f} MB packed", flush=True)
            size = extract_file(data, packed, target)
            print(f"  wrote {target} ({size / 1e6:,.1f} MB)", flush=True)
            paths.append(target)
    return paths


# 7-Zip archive (the database)


def read_number(data: bytes, position: int) -> tuple:
    """A 7-Zip variable-length number: the first byte's leading 1 bits say how many bytes follow."""
    first = data[position]
    mask = 0x80
    value = 0
    for extra in range(8):
        if not first & mask:
            value |= (first & (mask - 1)) << (8 * extra)
            return value, position + 1 + extra
        value |= data[position + 1 + extra] << (8 * extra)
        mask >>= 1
    return value, position + 9


def lzma2_dict_size(prop: int) -> int:
    if prop > 40:
        raise ValueError(f"Bad LZMA2 dictionary property {prop}")
    return 0xFFFFFFFF if prop == 40 else (2 | (prop & 1)) << (prop // 2 + 11)


@dataclass(frozen=True)
class SevenZipEntry:
    name: str
    packed_offset: int
    packed_size: int
    size: int
    dict_size: int
    crc: Optional[int]


def read_seven_zip(data: bytes) -> SevenZipEntry:
    """The one file in a single-file, LZMA2, unencrypted 7-Zip archive (or self-extractor)."""
    start = data.find(SEVEN_ZIP_SIGNATURE, 0, 16 * 1024 * 1024)
    if start < 0:
        raise ValueError("No 7-Zip archive found")
    next_offset, next_size, next_crc = struct.unpack_from("<QQI", data, start + 12)
    header_at = start + 32 + next_offset
    header = bytes(data[header_at:header_at + next_size])
    if zlib.crc32(header) != next_crc:
        raise ValueError("7-Zip header checksum doesn't match")
    if not header or header[0] != 0x01:
        raise ValueError("7-Zip header is compressed or encrypted, which this doesn't read")
    coder = header.find(LZMA2_CODER)
    if coder < 0 or header.count(LZMA2_CODER) != 1:
        raise ValueError("Expected one LZMA2 coder in the 7-Zip archive")
    dict_size = lzma2_dict_size(header[coder + 3])
    if header[coder + 4] != 0x0C:  # unpack sizes
        raise ValueError("Unexpected 7-Zip header layout")
    size, position = read_number(header, coder + 5)
    # The file's checksum: in the unpack info (0x0a, all defined) or in the substreams info that follows it.
    crc = None
    if header[position:position + 2] == b"\x0a\x01":
        crc = struct.unpack_from("<I", header, position + 2)[0]
    elif header[position:position + 4] == b"\x00\x08\x0a\x01":
        crc = struct.unpack_from("<I", header, position + 4)[0]
    # 7-Zip pack info: 0x06 (pack info), pack position, stream count, 0x09 (sizes), size
    if header[1:3] != b"\x04\x06":
        raise ValueError("Unexpected 7-Zip header layout")
    pack_position, position = read_number(header, 3)
    streams, position = read_number(header, position)
    if streams != 1 or header[position] != 0x09:
        raise ValueError("Expected one packed stream in the 7-Zip archive")
    packed_size, _ = read_number(header, position + 1)
    name = file_name(header)
    return SevenZipEntry(name, start + 32 + pack_position, packed_size, size, dict_size, crc)


def file_name(header: bytes) -> str:
    """The file name from the files info: 0x05, file count 1, then properties (id, size,
    data) until 0. Names are property 0x11: a 0 byte (stored here), then UTF-16 ending in 0.
    Other properties, like 0x19 padding, are skipped."""
    for match in re.finditer(rb"\x05\x01", header):
        position = match.end()
        try:
            while position < len(header) and header[position] != 0:
                prop = header[position]
                size, position = read_number(header, position + 1)
                if prop == 0x11 and size >= 3 and header[position] == 0:
                    text = header[position + 1:position + size].decode("utf-16-le")
                    if text.endswith("\x00") and text.count("\x00") == 1:
                        return text[:-1]
                position += size
        except (IndexError, UnicodeDecodeError):
            continue
    raise ValueError("No file name in the 7-Zip header")


def unpack_seven_zip(archive: Path, out_dir: Path) -> Path:
    """Write the one file in a 7-Zip self-extractor to out_dir, checking its size and checksum."""
    with open(archive, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        entry = read_seven_zip(data)
        target = out_dir / entry.name
        print(f"{entry.name}: {entry.packed_size / 1e9:.2f} GB packed, {entry.size / 1e9:.2f} GB unpacked", flush=True)
        decompress = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2,
                                                                        "dict_size": entry.dict_size}])
        crc = 0
        written = 0
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as sink:
            for start in range(0, entry.packed_size, CHUNK):
                raw = data[entry.packed_offset + start:entry.packed_offset + min(start + CHUNK, entry.packed_size)]
                chunk = decompress.decompress(raw)
                sink.write(chunk)
                crc = zlib.crc32(chunk, crc)
                written += len(chunk)
    if written != entry.size:
        raise ValueError(f"{entry.name} came out {written:,} bytes, expected {entry.size:,}")
    if entry.crc is not None and crc != entry.crc:
        raise ValueError(f"{entry.name} checksum doesn't match")
    print(f"  wrote {target}, size and checksum match", flush=True)
    return target


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("extract", help="Write the installer's files to a folder")
    unpack.add_argument("--installer", type=Path, default=INSTALLER)
    unpack.add_argument("--out", type=Path, default=OUT_DIR)
    database = commands.add_parser("database", help="Unpack the Hazus program database (syHazus)")
    database.add_argument("--archive", type=Path, default=DATABASE_ARCHIVE)
    database.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.command == "database":
        unpack_seven_zip(args.archive, args.out)
        return
    extract(args.installer, args.out)
    msi = args.out / "Hazus Pro.msi"
    if msi.exists():
        files = (args.out / "files").resolve()
        print(f'\nNext, unpack the .msi without installing it:\n  msiexec /a "{msi.resolve()}" /qb TARGETDIR="{files}"')


if __name__ == "__main__":
    main()
