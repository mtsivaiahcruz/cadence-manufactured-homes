import struct
import zlib

import pytest

from cadence_mh import hazus_installer as hi


def _installer(path, files):
    """A minimal Windows program with an InstallShield payload appended."""
    head = bytearray(300)
    head[0:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, 64)
    head[64:68] = b"PE\x00\x00"
    struct.pack_into("<H", head, 64 + 6, 1)  # one section
    struct.pack_into("<H", head, 64 + 20, 0)  # no optional header
    struct.pack_into("<II", head, 64 + 24 + 16, 100, 200)  # section: 100 bytes at 200
    payload = bytearray(hi.SIGNATURE + struct.pack("<H", len(files)))
    payload += bytes(hi.STREAM_HEADER_SIZE - len(payload))
    for name, content in files:
        name_bytes = (name + "\x00").encode("utf-16-le")
        packed = hi.scramble(zlib.compress(content), hi.key_block(name))
        header = struct.pack("<II", len(name_bytes), 6) + bytes(2) + struct.pack("<I", len(packed))
        header += bytes(hi.FILE_HEADER_SIZE - len(header))
        payload += header + name_bytes + packed
    path.write_bytes(bytes(head) + bytes(payload) + b"signature")
    return path


def test_unscramble_undoes_scramble_across_blocks():
    key = hi.key_block("Hazus Pro.msi")
    plain = bytes(range(256)) * 10
    assert hi.unscramble(hi.scramble(plain, key), key) == plain


def test_extract_writes_each_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hi, "CHUNK", 2048)  # several chunks per file
    big = bytes((i * 7) % 251 for i in range(50_000))
    installer = _installer(tmp_path / "setup.exe", [("0x0409.ini", b"[0x0409]\r\n"), ("Hazus Pro.msi", big)])
    paths = hi.extract(installer, tmp_path / "out")
    assert [p.name for p in paths] == ["0x0409.ini", "Hazus Pro.msi"]
    assert paths[0].read_bytes() == b"[0x0409]\r\n"
    assert paths[1].read_bytes() == big


def test_list_files_rejects_a_program_without_a_payload(tmp_path):
    path = _installer(tmp_path / "setup.exe", [])
    data = bytearray(path.read_bytes())
    data[300:302] = b"XX"
    with pytest.raises(ValueError):
        hi.list_files(bytes(data))


def _number(value):
    return b"\xf0" + value.to_bytes(4, "little")


def _seven_zip(path, name, content, prefix=b"MZ" + bytes(500)):
    """A single-file LZMA2 7-Zip archive laid out like syHazus_data.exe."""
    import lzma
    packed = lzma.compress(content, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 16}])
    names = name.encode("utf-16-le") + b"\x00\x00"
    header = (b"\x01\x04\x06\x00\x01\x09" + _number(len(packed)) + b"\x00\x07\x0b\x01\x00\x01\x21\x21\x01\x08\x0c"
              + _number(len(content)) + b"\x00\x08\x0a\x01" + struct.pack("<I", zlib.crc32(content))
              + b"\x00\x00\x05\x01\x19\x04" + bytes(4)  # padding property, as in the real archive
              + b"\x11" + bytes([len(names) + 1]) + b"\x00" + names + b"\x00\x00")
    start = hi.SEVEN_ZIP_SIGNATURE + b"\x00\x04" + bytes(4) + struct.pack("<QQI", len(packed), len(header), zlib.crc32(header))
    path.write_bytes(prefix + start + packed + header)
    return path


def test_read_number_handles_short_and_long_forms():
    assert hi.read_number(b"\x05", 0) == (5, 1)
    assert hi.read_number(b"\xf0\x00\x00\x80\xcc", 0) == (0xCC800000, 5)


def test_unpack_seven_zip_writes_the_file_and_checks_it(tmp_path, monkeypatch):
    monkeypatch.setattr(hi, "CHUNK", 4096)
    content = bytes((i * 31) % 253 for i in range(100_000))
    archive = _seven_zip(tmp_path / "syHazus_data.exe", "syHazus_Primary.mdf", content)
    entry = hi.read_seven_zip(archive.read_bytes())
    assert entry.name == "syHazus_Primary.mdf" and entry.size == len(content) and entry.dict_size == 1 << 16
    target = hi.unpack_seven_zip(archive, tmp_path / "out")
    assert target.read_bytes() == content


def test_unpack_seven_zip_catches_a_bad_checksum(tmp_path):
    content = b"hazus" * 1000
    archive = _seven_zip(tmp_path / "a.exe", "x.mdf", content)
    data = bytearray(archive.read_bytes())
    crc_at = data.rfind(struct.pack("<I", zlib.crc32(content)))
    data[crc_at] ^= 0xFF
    # Keep the header's own checksum right so only the file checksum is wrong.
    start = data.find(hi.SEVEN_ZIP_SIGNATURE)
    next_offset, next_size = struct.unpack_from("<QQ", data, start + 12)
    header = bytes(data[start + 32 + next_offset:start + 32 + next_offset + next_size])
    struct.pack_into("<I", data, start + 28, zlib.crc32(header))
    archive.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        hi.unpack_seven_zip(archive, tmp_path / "out")
