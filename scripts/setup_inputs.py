"""Put the clinical CSV, KiTS metadata and scan manifest in place for a fresh clone."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from scripts.download_renal_unest import fetch
from src.patient_matching import canonical_id
from src.series_finder import discover
from src.updated_data import clinical_labels

KITS_JSON_URL = 'https://raw.githubusercontent.com/neheller/kits19/master/data/kits.json'
EXPECTED_PATIENTS = 183
MAX_MISSING = 5
MAX_DEPTH = 5
NEEDED_COLUMNS = {'patient_id', 'age_at_nephrectomy', 'body_mass_index', 'radiographic_size', 'gender',
                  'smoking_history', 'ischemia_time', 'malignant', 'tumor_histologic_subtype',
                  'tumor_isup_grade', 'tumor_necrosis', 'pathology_t_stage'}
MANIFEST_COLUMNS = ['patient_id', 'arterial_path', 'segmentation_path']


class SetupStop(Exception):
    """An input problem the user has to resolve."""


def selected_patients(path: Path, config: dict, expected: int) -> list[str]:
    """Return the IDs of the modeling patients, refusing a table that is not the expected cohort."""
    try:
        data = clinical_labels({**config, 'clinical_path': str(path)})
    except (ValueError, KeyError, AttributeError) as exc:
        raise SetupStop(f'{path} is not a usable clinical CSV: {exc}') from exc
    patients = sorted(data.loc[data.subtype >= 0, 'patient_id'])
    if len(patients) != expected:
        raise SetupStop(f'{path} selects {len(patients)} patients, expected {expected}; is this the right CSV?')
    return patients


def find_clinical_csv(root: Path) -> Path:
    """Find the one clinical CSV next to the project; identical copies count once."""
    matches = []
    for folder in [root, root / 'clinical', root / 'data', root.parent]:
        for path in sorted(folder.glob('*.csv')) if folder.is_dir() else []:
            try:
                columns = set(pd.read_csv(path, nrows=0).columns)
            except (OSError, ValueError):
                continue
            if NEEDED_COLUMNS <= columns:
                matches.append(path)
    if not matches:
        raise SetupStop('No clinical CSV with the needed columns in the project folder, clinical/, data/ or the '
                        f'parent folder. Needed columns: {", ".join(sorted(NEEDED_COLUMNS))}')
    candidates = [p for p in matches if 'updated' in p.name.lower()] or matches
    distinct = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in reversed(candidates)}
    if len(distinct) > 1:
        raise SetupStop('Several different clinical CSVs found; keep only the right one:\n'
                        + '\n'.join(f'  {p}' for p in candidates))
    return candidates[0]


def ensure_clinical(root: Path, config: dict, expected: int) -> list[str]:
    """Copy the clinical CSV into place if needed and return the selected patient IDs."""
    target = root / config['clinical_path']
    if target.exists():
        return selected_patients(target, config, expected)
    source = find_clinical_csv(root)
    patients = selected_patients(source, config, expected)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    print(f'Clinical CSV: copied {source} to {target}')
    return patients


def ensure_kits_json(root: Path, config: dict) -> None:
    """Download the original KiTS metadata if it is missing."""
    target = root / config['source_metadata']
    if target.exists():
        return
    temporary = target.with_suffix('.part')
    try:
        fetch(KITS_JSON_URL, temporary)
        json.loads(temporary.read_text())
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        temporary.unlink(missing_ok=True)
        raise SetupStop(f'Could not download {KITS_JSON_URL}: {exc}') from exc
    temporary.replace(target)


def patient_folders(data: Path) -> dict[str, list[Path]]:
    """Map patient IDs to case_XXXXX / KiTS-XXXXX folders, at most MAX_DEPTH levels below data/."""
    found = {}
    for current, names, _ in os.walk(data, followlinks=True):
        here = Path(current)
        depth = len(here.relative_to(data).parts) + 1
        descend = []
        for name in sorted(names):
            try:
                found.setdefault(canonical_id(name), []).append(here / name)
            except ValueError:
                if name != '__MACOSX':
                    descend.append(name)
        names[:] = descend if depth < MAX_DEPTH else []
    return {pid: sorted(paths, key=lambda p: (len(p.parts), str(p))) for pid, paths in found.items()}


def locate_pair(folders: list[Path]) -> tuple[Path, Path]:
    """Return the arterial and segmentation paths: NIfTI first, then DICOM. Raise ValueError with the reason."""
    for folder in folders:
        image, mask = folder / 'imaging.nii.gz', folder / 'segmentation.nii.gz'
        if image.is_file() and mask.is_file():
            return image, mask
    reasons = []
    for folder in folders:
        series = discover(folder)
        arterial = [s['path'] for s in series if s['phase'] == 'arterial']
        segmentation = [s['path'] for s in series if s['phase'] == 'segmentation']
        if len(arterial) == 1 and len(segmentation) == 1:
            return Path(arterial[0]), Path(segmentation[0])
        if series:
            reasons.append(f'{folder}: {len(arterial)} arterial and {len(segmentation)} segmentation series, need one of each')
        else:
            reasons.append(f'{folder}: no imaging.nii.gz + segmentation.nii.gz pair and no DICOM series')
    raise ValueError('; '.join(reasons) or 'no case_XXXXX or KiTS-XXXXX folder in data/')


def usable_rows(root: Path, manifest: Path, patients: list[str]) -> set[str]:
    """Patients whose two paths in an existing manifest are still on disk."""
    try:
        old = pd.read_csv(manifest)
    except (OSError, ValueError):
        return set()
    if not set(MANIFEST_COLUMNS) <= set(old.columns) or old.patient_id.duplicated().any():
        return set()
    old = old.loc[old.patient_id.isin(patients)].dropna(subset=['arterial_path', 'segmentation_path'])
    return {r.patient_id for r in old.itertuples(index=False)
            if (root / str(r.arterial_path)).exists() and (root / str(r.segmentation_path)).exists()}


def ensure_manifest(root: Path, config: dict, patients: list[str]) -> int:
    """Keep a working manifest, otherwise build one from data/. Return the number of patients with scans."""
    manifest = root / config['previous_manifest']
    known = usable_rows(root, manifest, patients) if manifest.exists() else set()
    if len(known) == len(patients):
        print(f'Scans found: {len(known)} of {len(patients)}')
        return len(known)
    folders = patient_folders(root / 'data')
    rows, reasons = [], {}
    for pid in patients:
        try:
            arterial, segmentation = locate_pair(folders.get(pid, []))
        except ValueError as exc:
            reasons[pid] = str(exc)
            continue
        rows.append([pid, str(arterial.relative_to(root)), str(segmentation.relative_to(root))])
    # Rerunning with the same scans must not replace the manifest again.
    keep = len(known) >= len(rows) and len(known) > 0
    count = len(known) if keep else len(rows)
    print(f'Scans found: {count} of {len(patients)}')
    missing = [p for p in patients if p not in known] if keep else list(reasons)
    details = '\n'.join(f'  {p}: {reasons.get(p, "paths in the existing manifest do not exist")}' for p in missing)
    if len(missing) > MAX_MISSING:
        raise SetupStop(f'{len(missing)} patients have no usable scans (at most {MAX_MISSING} allowed):\n{details}')
    if missing:
        print(f'Continuing without:\n{details}')
    if keep:
        return count
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        backup = manifest.with_name(f'{manifest.stem}.backup-{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns() % 10**9:09d}.csv')
        shutil.copy2(manifest, backup)
        print(f'Existing manifest backed up to {backup}')
    temporary = manifest.with_suffix('.tmp')
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(temporary, index=False)
    temporary.replace(manifest)
    return count


def setup(root: Path, config: dict, expected: int = EXPECTED_PATIENTS) -> int:
    """Prepare every input below ``root``; return the number of patients with scans."""
    patients = ensure_clinical(root, config, expected)
    ensure_kits_json(root, config)
    return ensure_manifest(root, config, patients)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/updated_four_task.yaml')
    args = parser.parse_args(argv)
    try:
        setup(Path.cwd(), json.loads(Path(args.config).read_text()))
    except SetupStop as exc:
        sys.exit(f'STOP: {exc}')


if __name__ == '__main__':
    main()
