from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

Scalar = str | int | float | bool


def clean_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Scalar]:
    if not metadata:
        return {}

    cleaned: dict[str, Scalar] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        elif isinstance(value, list):
            cleaned[str(key)] = ",".join(str(item) for item in value)
        elif isinstance(value, dict):
            cleaned[str(key)] = json.dumps(value, sort_keys=True)
        else:
            cleaned[str(key)] = str(value)
    return cleaned
