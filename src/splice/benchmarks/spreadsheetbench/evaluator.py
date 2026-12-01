"""SpreadsheetBench cell-value evaluator."""

from __future__ import annotations

import datetime
import re
from pathlib import Path

_CELL_RANGE = re.compile(
    r"^(?P<start_col>[A-Za-z]+)(?P<start_row>\d*)"
    r"(?::(?P<end_col>[A-Za-z]*)(?P<end_row>\d*))?$"
)
_QUALIFIED_RANGE = re.compile(
    r"(?:'(?P<quoted_sheet>(?:[^']|'')+)'|(?P<bare_sheet>[^!,]+))!"
    r"(?P<cell_range>[A-Za-z]+\d*(?::[A-Za-z]*\d*)?)"
)


def _datetime_to_float(value: datetime.datetime) -> float:
    start = datetime.datetime(1899, 12, 30)
    delta = value - start
    return delta.days + delta.seconds / 86_400.0


def transform_value(value):
    if isinstance(value, bool):
        return round(float(value), 2)
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, datetime.time):
        return str(value)[:-3]
    if isinstance(value, datetime.datetime):
        return round(_datetime_to_float(value), 0)
    if isinstance(value, str):
        try:
            return round(float(value), 2)
        except ValueError:
            return value
    return value


def compare_cell_value(left, right) -> bool:
    left = transform_value(left)
    right = transform_value(right)
    if left in ("", None) and right in ("", None):
        return True
    return type(left) is type(right) and left == right


def generate_cell_names(cell_range: str) -> list[str]:
    if ":" not in cell_range:
        return [cell_range]
    start, end = cell_range.split(":", 1)
    start_col, start_row = _split_cell(start)
    end_col, end_row = _split_cell(end)
    return [
        f"{_column_name(column)}{row}"
        for column in range(
            _column_number(start_col),
            _column_number(end_col) + 1,
        )
        for row in range(start_row, end_row + 1)
    ]


def qualified_answer_ranges(
    answer_position: str,
    sheet_names: list[str],
) -> list[tuple[str, str]]:
    text = answer_position.strip()
    matches: dict[int, tuple[int, str, str]] = {}
    for sheet_name in sorted(sheet_names, key=len, reverse=True):
        prefixes = {
            f"'{sheet_name}'!",
            f"{sheet_name}!",
            f"{sheet_name}'!",
            f"'{sheet_name}!'",
            f"'{sheet_name}!",
        }
        for prefix in sorted(prefixes, key=len, reverse=True):
            start = 0
            while (index := text.find(prefix, start)) >= 0:
                range_start = index + len(prefix)
                range_end = text.find(",", range_start)
                if range_end < 0:
                    range_end = len(text)
                cell_range = text[range_start:range_end].strip().strip("'\"")
                previous = matches.get(index)
                if cell_range and (previous is None or len(prefix) > previous[0]):
                    matches[index] = (
                        len(prefix),
                        sheet_name,
                        cell_range,
                    )
                start = index + 1
    if matches:
        parsed = []
        consumed_until = 0
        for index in sorted(matches):
            prefix_length, sheet_name, cell_range = matches[index]
            if index < consumed_until:
                continue
            parsed.append((sheet_name, cell_range))
            consumed_until = index + prefix_length + len(cell_range)
        return parsed
    qualified = [
        (
            (match.group("quoted_sheet") or match.group("bare_sheet"))
            .replace("''", "'")
            .strip()
            .strip("'\""),
            match.group("cell_range"),
        )
        for match in _QUALIFIED_RANGE.finditer(text)
    ]
    if qualified:
        return qualified
    if "!" not in text and sheet_names:
        return [
            (sheet_names[0], cell_range.strip().strip("'\""))
            for cell_range in text.split(",")
            if cell_range.strip()
        ]
    raise ValueError(
        f"cannot parse SpreadsheetBench answer position: {answer_position!r}"
    )


def normalize_cell_range(cell_range: str, *, max_row: int) -> str:
    match = _CELL_RANGE.fullmatch(cell_range.strip())
    if match is None:
        raise ValueError(f"invalid SpreadsheetBench cell range: {cell_range!r}")
    start_col = match.group("start_col").upper()
    start_row = match.group("start_row")
    end_col = match.group("end_col")
    end_row = match.group("end_row")
    if end_col is None:
        if not start_row:
            raise ValueError(f"invalid SpreadsheetBench cell: {cell_range!r}")
        return f"{start_col}{start_row}"
    if not start_row and end_col and not end_row:
        return f"{start_col}1:{end_col.upper()}{max_row}"
    if start_row and not end_col and end_row:
        return f"{start_col}{start_row}:{start_col}{end_row}"
    if start_row and end_col and end_row:
        return f"{start_col}{start_row}:{end_col.upper()}{end_row}"
    raise ValueError(f"invalid SpreadsheetBench cell range: {cell_range!r}")


def compare_workbooks(
    golden_path: str | Path,
    output_path: str | Path,
    answer_position: str,
) -> tuple[bool, str]:
    import openpyxl

    output = Path(output_path)
    if not output.is_file():
        return False, "output file does not exist"
    try:
        golden = openpyxl.load_workbook(
            golden_path,
            data_only=True,
        )
        predicted = openpyxl.load_workbook(
            output_path,
            data_only=True,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"could not load workbook: {exc}"
    try:
        try:
            ranges = qualified_answer_ranges(
                answer_position,
                list(golden.sheetnames),
            )
        except ValueError as exc:
            return False, str(exc)
        if not ranges:
            return False, "answer position contains no ranges"
        for sheet_name, cell_range in ranges:
            if sheet_name not in predicted.sheetnames:
                return False, f"worksheet not found: {sheet_name}"
            try:
                normalized = normalize_cell_range(
                    cell_range,
                    max_row=max(1, golden[sheet_name].max_row),
                )
                coordinates = generate_cell_names(normalized)
            except ValueError as exc:
                return False, str(exc)
            for coordinate in coordinates:
                expected = golden[sheet_name][coordinate].value
                actual = predicted[sheet_name][coordinate].value
                if not compare_cell_value(expected, actual):
                    return (
                        False,
                        f"value@{sheet_name}!{coordinate}: "
                        f"expected={expected!r} actual={actual!r}",
                    )
        return True, ""
    finally:
        golden.close()
        predicted.close()


def _split_cell(value: str) -> tuple[str, int]:
    letters = "".join(character for character in value if character.isalpha())
    digits = "".join(character for character in value if character.isdigit())
    if not letters or not digits:
        raise ValueError(f"invalid cell address: {value}")
    return letters.upper(), int(digits)


def _column_number(name: str) -> int:
    value = 0
    for character in name:
        value = value * 26 + ord(character) - ord("A") + 1
    return value


def _column_name(number: int) -> str:
    name = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        name = chr(ord("A") + remainder) + name
    return name
