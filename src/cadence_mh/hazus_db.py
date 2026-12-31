"""Read tables out of a Hazus state database file (SQL Server .mdf) without SQL Server.

Hazus state databases ship as a detached SQL Server data file. This reads just
enough of the on-disk format to pull rows from a plain table: 8 KB pages, the
system catalog (object names, columns, rowsets, and allocation units), and
fixed- and variable-length columns in data records. It handles the column types
the Hazus hurricane tables use (integers, real, float, numeric, and character
columns). Other types come back as raw bytes, and bit columns aren't supported.

    with HazusDatabase("data/raw/hazus/FL.mdf") as db:
        rows = db.read_table("huHazardMapWindSpeed")
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

PAGE_SIZE = 8192
DATA_PAGE = 1
IN_ROW_DATA = 1

# Object ids of the system tables this reads.
SYSSCHOBJS = 34  # objects: id and name
SYSCOLPARS = 41  # columns: object id, column id, type, length, precision, scale, name
SYSROWSETS = 5  # rowsets: rowset id and the object and index it belongs to
SYSALLOCUNITS = 7  # allocation units: id, type, and owning rowset

# SQL Server type ids (sys.types.system_type_id).
TINYINT, SMALLINT, INT, BIGINT = 48, 52, 56, 127
REAL, FLOAT = 59, 62
DECIMAL, NUMERIC = 106, 108
BIT = 104
VARCHAR, CHAR, NVARCHAR, NCHAR = 167, 175, 231, 239
VARIABLE_TYPES = {VARCHAR, NVARCHAR, 165, 34, 35, 99, 240, 241, 98}  # var-length or LOB/UDT
INTEGER_FORMATS = {TINYINT: "<B", SMALLINT: "<h", INT: "<i", BIGINT: "<q", REAL: "<f", FLOAT: "<d"}


@dataclass(frozen=True)
class Column:
    colid: int
    name: str
    type_id: int
    length: int
    precision: int
    scale: int

    @property
    def variable(self) -> bool:
        return self.type_id in VARIABLE_TYPES or self.length == -1


class HazusDatabase:
    """Read-only view of a SQL Server .mdf file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self.data = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        count = len(self.data) // PAGE_SIZE
        # Page header fields for every page, read as strided views of the file.
        self.page_type = np.ndarray((count,), np.uint8, self.data, 1, (PAGE_SIZE,))
        self.page_index_id = np.ndarray((count,), "<u2", self.data, 6, (PAGE_SIZE,))
        self.page_object_id = np.ndarray((count,), "<i4", self.data, 24, (PAGE_SIZE,))

    def close(self) -> None:
        # Drop the numpy views before closing the map they point into.
        del self.page_type, self.page_index_id, self.page_object_id
        self.data.close()
        self._file.close()

    def __enter__(self) -> "HazusDatabase":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # Pages and records

    def data_pages(self, object_id: int, index_id: int = 0) -> np.ndarray:
        """Page numbers of data pages that belong to an allocation unit."""
        match = (self.page_type == DATA_PAGE) & (self.page_object_id == object_id)
        if index_id:
            match &= self.page_index_id == index_id
        return np.nonzero(match)[0]

    def records(self, page: int) -> Iterator[int]:
        """File offsets of the data records on a page, skipping ghosts and forwarding stubs."""
        base = page * PAGE_SIZE
        slots = struct.unpack_from("<h", self.data, base + 22)[0]
        for slot in range(max(slots, 0)):
            offset = struct.unpack_from("<H", self.data, base + PAGE_SIZE - 2 * (slot + 1))[0]
            if offset < 96 or offset >= PAGE_SIZE:
                continue
            record_type = (self.data[base + offset] >> 1) & 7
            if record_type in (0, 1):  # primary or forwarded record
                yield base + offset

    def variable_columns(self, record: int) -> Tuple[List[bytes], bytes, int]:
        """Variable-length column values, the null bitmap, and the column count of a record."""
        fixed_end = struct.unpack_from("<H", self.data, record + 2)[0]
        column_count = struct.unpack_from("<H", self.data, record + fixed_end)[0]
        bitmap_size = (column_count + 7) // 8
        null_bitmap = bytes(self.data[record + fixed_end + 2:record + fixed_end + 2 + bitmap_size])
        values: List[bytes] = []
        if self.data[record] & 0x20:  # has variable-length columns
            position = record + fixed_end + 2 + bitmap_size
            count = struct.unpack_from("<H", self.data, position)[0]
            ends = [struct.unpack_from("<H", self.data, position + 2 + 2 * k)[0] & 0x7FFF for k in range(count)]
            start = position + 2 + 2 * count
            for end in ends:
                values.append(bytes(self.data[start:record + end]))
                start = record + end
        return values, null_bitmap, column_count

    # System catalog

    def _system_records(self, object_id: int) -> Iterator[int]:
        for page in self.data_pages(object_id):
            yield from self.records(int(page))

    def object_ids(self, name: str) -> List[int]:
        """Ids of objects with this exact name."""
        ids = []
        for record in self._system_records(SYSSCHOBJS):
            values, _, _ = self.variable_columns(record)
            if values and values[0].decode("utf-16-le", "replace") == name:
                ids.append(struct.unpack_from("<i", self.data, record + 4)[0])
        return sorted(set(ids))

    def columns(self, object_id: int) -> List[Column]:
        columns = {}
        for record in self._system_records(SYSCOLPARS):
            if struct.unpack_from("<i", self.data, record + 4)[0] != object_id:
                continue
            if struct.unpack_from("<h", self.data, record + 8)[0] != 0:
                continue  # parameters, not columns
            colid = struct.unpack_from("<i", self.data, record + 10)[0]
            type_id = self.data[record + 14]
            length = struct.unpack_from("<h", self.data, record + 19)[0]
            precision, scale = self.data[record + 21], self.data[record + 22]
            values, _, _ = self.variable_columns(record)
            name = values[0].decode("utf-16-le", "replace") if values else f"col{colid}"
            columns[colid] = Column(colid, name, type_id, length, precision, scale)
        return [columns[key] for key in sorted(columns)]

    def allocation_units(self, object_id: int) -> List[Tuple[int, int]]:
        """(page object id, page index id) of the in-row data of a table's heap or clustered index."""
        rowsets = []
        for record in self._system_records(SYSROWSETS):
            rowset_id, _, owner, index = struct.unpack_from("<qBii", self.data, record + 4)
            if owner == object_id and index in (0, 1):
                rowsets.append(rowset_id)
        units = []
        for record in self._system_records(SYSALLOCUNITS):
            unit_id, unit_type, owner = struct.unpack_from("<qBq", self.data, record + 4)
            if owner in rowsets and unit_type == IN_ROW_DATA:
                units.append(((unit_id >> 16) & 0xFFFFFFFF, unit_id >> 48))
        return units

    # Tables

    def read_table(self, name: str, columns: Optional[Sequence[str]] = None) -> List[Dict[str, object]]:
        """All rows of a table, as dicts of column name to value.

        If more than one object has the name, the one with the most rows is read.
        """
        best: List[Dict[str, object]] = []
        ids = self.object_ids(name)
        if not ids:
            raise KeyError(f"No table named {name} in {self.path}")
        for object_id in ids:
            schema = self.columns(object_id)
            rows = []
            for page_object, page_index in self.allocation_units(object_id):
                for page in self.data_pages(page_object, page_index):
                    for record in self.records(int(page)):
                        rows.append(self.decode_record(record, schema))
            if len(rows) > len(best):
                best = rows
        if columns is not None:
            best = [{key: row[key] for key in columns} for row in best]
        return best

    def decode_record(self, record: int, schema: Sequence[Column]) -> Dict[str, object]:
        variable_values, null_bitmap, column_count = self.variable_columns(record)
        row: Dict[str, object] = {}
        position = record + 4
        variable_index = 0
        for ordinal, column in enumerate(schema):
            is_null = ordinal < column_count and bool(null_bitmap[ordinal // 8] >> (ordinal % 8) & 1)
            if column.variable:
                raw = variable_values[variable_index] if variable_index < len(variable_values) else None
                variable_index += 1
                row[column.name] = None if is_null or raw is None else decode_value(column, raw)
            else:
                if column.type_id == BIT:
                    raise NotImplementedError(f"bit column {column.name} isn't supported")
                raw = bytes(self.data[position:position + column.length])
                position += column.length
                row[column.name] = None if is_null else decode_value(column, raw)
        return row


def decode_value(column: Column, raw: bytes) -> object:
    """Turn the stored bytes of one column into a Python value."""
    if column.type_id in INTEGER_FORMATS:
        return struct.unpack(INTEGER_FORMATS[column.type_id], raw)[0]
    if column.type_id in (DECIMAL, NUMERIC):
        return decode_numeric(raw, column.scale)
    if column.type_id in (NVARCHAR, NCHAR):
        return raw.decode("utf-16-le").rstrip()
    if column.type_id in (VARCHAR, CHAR):
        return raw.decode("latin-1").rstrip()
    return raw


def decode_numeric(raw: bytes, scale: int) -> float:
    """SQL Server numeric/decimal: a sign byte (1 positive, 0 negative), then the
    unscaled integer, little-endian."""
    magnitude = int.from_bytes(raw[1:], "little") / 10 ** scale
    return magnitude if raw[0] == 1 else -magnitude
