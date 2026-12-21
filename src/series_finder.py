"""Metadata-based arterial series discovery with phase conflict rejection."""
import re
from pathlib import Path
import pydicom

def phase(description: str) -> str:
    text = description.lower()
    arterial = bool(re.search(r"arterial|corticomedullary|\bart\b", text))
    other = bool(re.search(r"non.?contrast|pre.?contrast|delayed|late|venous|nephrographic", text))
    if arterial and other:
        return "ambiguous"
    if arterial:
        return "arterial"
    return "segmentation" if "seg" in text else "other"

def discover(patient: Path) -> list[dict]:
    result = []
    for directory in sorted(p for p in patient.rglob("*") if p.is_dir()):
        paths = sorted(directory.glob("*.dcm"))
        if not paths:
            continue
        try:
            metadata = pydicom.dcmread(paths[0], stop_before_pixels=True)
            description = str(getattr(metadata, "SeriesDescription", ""))
            modality = str(getattr(metadata, "Modality", ""))
            identified = "segmentation" if modality == "SEG" else phase(description)
            # Directory naming can recover missing description, but cannot override a conflicting phase.
            if identified == "other" and not description:
                identified = phase(directory.name)
            result.append({"path": str(directory), "description": description,
                           "phase": identified, "modality": modality,
                           "uid": str(getattr(metadata, "SeriesInstanceUID", "")), "error": ""})
        except (OSError, ValueError, AttributeError, pydicom.errors.InvalidDicomError) as exc:
            result.append({"path": str(directory), "description": directory.name,
                           "phase": "unreadable", "modality": "", "uid": "", "error": str(exc)})
    return result
