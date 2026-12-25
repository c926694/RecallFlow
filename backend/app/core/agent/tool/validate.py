from typing import Any

from jsonschema import Draft202012Validator


def cast_params(args: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    props = schema.get("properties") or {}
    casted: dict[str, Any] = dict(args)
    for key, spec in props.items():
        if key not in casted or casted[key] is None:
            continue
        expected = spec.get("type")
        val = casted[key]
        if expected == "integer" and isinstance(val, str):
            try:
                casted[key] = int(val.strip())
            except ValueError:
                pass
        elif expected == "number" and isinstance(val, str):
            try:
                casted[key] = float(val.strip())
            except ValueError:
                pass
        elif expected == "boolean" and isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "1", "yes"}:
                casted[key] = True
            elif low in {"false", "0", "no"}:
                casted[key] = False
        elif expected == "string" and isinstance(val, (int, float, bool)):
            casted[key] = str(val)
        elif expected == "array" and isinstance(val, str):
            casted[key] = [val]
    return casted


def validate_params(args: dict[str, Any], schema: dict[str, Any]) -> None:
    if not schema:
        return
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        path = ".".join(str(p) for p in first.path) or "参数"
        raise ValueError(f"工具参数校验失败（{path}）：{first.message}")
