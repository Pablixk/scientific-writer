"""Turn a pydantic model into prompt text that weaker models can follow.

Raw JSON Schema (with $defs/$ref) is easy to misread; a skeleton with the exact key names and
placeholder values is much more reliable.
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel


def _skeleton(node: dict[str, Any], defs: dict[str, Any]) -> Any:
    if "$ref" in node:
        return _skeleton(defs[node["$ref"].rsplit("/", 1)[-1]], defs)
    if "anyOf" in node:
        options = [o for o in node["anyOf"] if o.get("type") != "null"]
        return _skeleton(options[0], defs) if options else None
    if "enum" in node:
        return " | ".join(str(v) for v in node["enum"])
    kind = node.get("type")
    if kind == "object":
        return {k: _skeleton(v, defs) for k, v in node.get("properties", {}).items()}
    if kind == "array":
        return [_skeleton(node.get("items", {}), defs)]
    if kind in ("number", "integer"):
        lo, hi = node.get("minimum"), node.get("maximum")
        return f"<number {lo} to {hi}>" if lo is not None and hi is not None else "<number>"
    if kind == "boolean":
        return "<true|false>"
    if kind == "string":
        return "<string>"
    return "<value>"


def json_skeleton(model: type[BaseModel]) -> str:
    schema = model.model_json_schema()
    return json.dumps(_skeleton(schema, schema.get("$defs", {})), ensure_ascii=False, indent=2)


def required_keys(model: type[BaseModel]) -> list[str]:
    return list(model.model_json_schema().get("required", []))


def output_format_instructions(model: type[BaseModel]) -> str:
    required = ", ".join(f"`{k}`" for k in required_keys(model)) or "none"
    return (
        "## Output format\n"
        "Reply with ONE valid JSON object and nothing else (no prose, no code fences). "
        "Use EXACTLY these key names (replace the <placeholders> with real values; arrays may contain "
        "several items; strings that hold prose must be valid JSON strings with escaped newlines/quotes; "
        "numbers must be JSON numbers, not strings; for `a | b | c` choose exactly one value):\n"
        f"{json_skeleton(model)}\n"
        f"Required top-level keys: {required}."
    )
