"""Minimal JSON Schema (draft 2020-12 subset) validator using only the standard library.

Supports the keywords used by eval/schema/*.schema.json:
$ref, $defs, type (str or list), properties, required, additionalProperties (bool or schema),
items, enum, const, pattern, minLength, minimum, maximum, minItems, oneOf, allOf, if/then.
Unknown keywords (description, title, default, $id, $schema) are ignored.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def resolve_ref(ref: str, root: dict) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref: {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        node = node[part]
    return node


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def validate(instance: Any, schema: dict, root: dict | None = None, path: str = "$") -> list[str]:
    """Return a list of human-readable errors; empty list means valid."""
    errors: list[str] = []
    if root is None:
        root = schema
    if "$ref" in schema:
        return validate(instance, resolve_ref(schema["$ref"], root), root, path)
    if "type" in schema:
        expected = schema["type"]
        options = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(instance, t) for t in options):
            return [f"{path}: expected type {expected}, got {type(instance).__name__}"]
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}, got {instance!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")
    if "oneOf" in schema:
        matching = [branch for branch in schema["oneOf"] if not validate(instance, branch, root, path)]
        if len(matching) != 1:
            errors.append(f"{path}: expected exactly one oneOf branch to match, got {len(matching)}")
    for branch in schema.get("allOf", []):
        errors.extend(validate(instance, branch, root, path))
    if "if" in schema:
        if not validate(instance, schema["if"], root, path) and "then" in schema:
            errors.extend(validate(instance, schema["then"], root, path))
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: {instance!r} does not match pattern {schema['pattern']!r}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array has fewer than minItems {schema['minItems']}")
        if "items" in schema:
            for i, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], root, f"{path}[{i}]"))
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing required property {key!r}")
        props = schema.get("properties", {})
        for key, value in instance.items():
            if key in props:
                errors.extend(validate(value, props[key], root, f"{path}.{key}"))
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    errors.append(f"{path}: unexpected property {key!r}")
                elif isinstance(extra, dict):
                    errors.extend(validate(value, extra, root, f"{path}.{key}"))
    return errors


def load_schema(name: str) -> dict:
    """Load eval/schema/<name> from the repo (works locally and in the uploaded remote tree)."""
    path = Path(__file__).resolve().parents[1] / "schema" / name
    return json.loads(path.read_text(encoding="utf-8"))
