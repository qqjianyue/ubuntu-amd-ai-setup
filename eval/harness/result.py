"""Write standard result files (summary.json + requests.jsonl) with schema self-check."""
from __future__ import annotations

import json
from pathlib import Path

from . import schema_check


class ResultSchemaError(ValueError):
    pass


def validate_summary(summary: dict) -> None:
    schema = schema_check.load_schema("summary.schema.json")
    errors = schema_check.validate(summary, schema)
    if errors:
        raise ResultSchemaError("summary.json schema errors:\n" + "\n".join(errors[:20]))


def validate_rows(rows: list[dict]) -> None:
    schema = schema_check.load_schema("request.schema.json")
    errors: list[str] = []
    for index, row in enumerate(rows):
        errors.extend(schema_check.validate(row, schema, path=f"$[{index}]"))
    if errors:
        raise ResultSchemaError("requests.jsonl schema errors:\n" + "\n".join(errors[:20]))


def write_result(out_dir, summary: dict, rows: list[dict]) -> Path:
    """Validate against eval/schema/*.schema.json, then write both files (UTF-8, LF)."""
    validate_summary(summary)
    validate_rows(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (out / "requests.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out
