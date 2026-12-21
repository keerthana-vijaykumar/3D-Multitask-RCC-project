"""Explicit identifier matching; never use clinical row order."""
import re

def canonical_id(value: str) -> str:
    match = re.fullmatch(r"(?:kits[-_]|case_)([0-9]+)", str(value).strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Unrecognized patient identifier: {value!r}")
    return f"KiTS-{int(match.group(1)):05d}"
