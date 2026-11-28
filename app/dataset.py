"""Input contract shared by the API, schema inspector and audit engine."""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 20_000
MIN_ROWS = 40
MAX_COLS = 80
MAX_HEADER_CHARS = 128
MAX_FIELD_CHARS = 16_384


class AuditError(ValueError):
    """A user-correctable dataset or configuration error."""


def validate_shape(frame: pd.DataFrame) -> None:
    if not MIN_ROWS <= len(frame) <= MAX_ROWS:
        raise AuditError(f'Use {MIN_ROWS:,}–{MAX_ROWS:,} rows.')
    if not 2 <= len(frame.columns) <= MAX_COLS:
        raise AuditError(f'Use 2–{MAX_COLS} columns.')
    validate_header(list(frame.columns))


def validate_header(names: list[str]) -> None:
    if any(
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or len(name) > MAX_HEADER_CHARS
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
        for name in names
    ) or len(set(names)) != len(names):
        raise AuditError('Column names must be unique, nonempty, trimmed text (128 characters maximum).')


def load_csv(content: bytes) -> pd.DataFrame:
    if not content or len(content) > MAX_BYTES:
        raise AuditError('Upload a CSV no larger than 8 MiB.')
    try:
        text = content.decode('utf-8-sig')
        if '\x00' in text:
            raise AuditError('CSV files must not contain NUL characters.')
        reader = csv.reader(io.StringIO(text, newline=''), strict=True)
        header = next(reader)
        if not 2 <= len(header) <= MAX_COLS:
            raise AuditError(f'Use 2–{MAX_COLS} columns.')
        validate_header(header)
        rows: list[list[str | float]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise AuditError(f'CSV line {reader.line_num}: expected {len(header)} fields, found {len(row)}.')
            if any(len(value) > MAX_FIELD_CHARS for value in row):
                raise AuditError(f'CSV line {reader.line_num}: fields must be at most {MAX_FIELD_CHARS:,} characters.')
            # Do not strip nonempty identifiers or interpret strings such as NA.
            rows.append([value if value.strip() else np.nan for value in row])
            if len(rows) > MAX_ROWS:
                raise AuditError(f'Use at most {MAX_ROWS:,} rows.')
    except (UnicodeError, csv.Error, StopIteration) as exc:
        raise AuditError('The file must be a valid UTF-8 CSV with a header and bounded field lengths.') from exc
    frame = pd.DataFrame(rows, columns=header)
    validate_shape(frame)
    return frame


def missing_values(column: pd.Series) -> pd.Series:
    """Treat whitespace-only text as missing without changing valid identifiers."""
    return column.isna() | column.map(lambda value: isinstance(value, str) and not value.strip())
