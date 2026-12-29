"""CSV loader for material master data."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import ValidationError

from .domain import MaterialRecord

REQUIRED_COLUMNS: tuple[str, ...] = (
    "material_code",
    "description",
    "category",
    "compatible_models",
    "supplier_code",
)
OPTIONAL_COLUMNS: tuple[str, ...] = ("lifecycle_status", "last_action", "buyer_note")
KNOWN_COLUMNS: frozenset[str] = frozenset(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
MODELS_SEPARATOR = "|"


def load_materials_csv(path: str | Path) -> list[MaterialRecord]:
    """Load and validate material records from a UTF-8 CSV file.

    ``compatible_models`` is a ``|``-separated list inside a single CSV cell.
    Raises ``FileNotFoundError`` or ``ValueError`` with the offending line number.
    """

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"material CSV not found: {csv_path}")

    records: list[MaterialRecord] = []
    seen_codes: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV {csv_path} is missing required columns: {', '.join(missing)}")

        for line_no, row in enumerate(reader, start=2):
            payload: dict[str, object] = {
                str(key): (value or "").strip()
                for key, value in row.items()
                if key in KNOWN_COLUMNS
            }
            models_cell = str(payload.get("compatible_models", ""))
            payload["compatible_models"] = [
                model.strip() for model in models_cell.split(MODELS_SEPARATOR) if model.strip()
            ]
            for optional_column in OPTIONAL_COLUMNS:
                payload.setdefault(optional_column, "")
            for blank_optional in ("lifecycle_status", "last_action"):
                if payload.get(blank_optional) == "":
                    payload.pop(blank_optional, None)
            payload["buyer_note"] = str(payload.get("buyer_note", ""))
            try:
                record = MaterialRecord.model_validate(payload)
            except ValidationError as exc:
                raise ValueError(f"invalid material row at line {line_no}: {exc}") from exc
            if record.material_code in seen_codes:
                raise ValueError(
                    f"duplicate material_code {record.material_code!r} at line {line_no}"
                )
            seen_codes.add(record.material_code)
            records.append(record)
    return records