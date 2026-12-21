"""Synthetic stand-in for the KiTS clinical CSV, so tests run without patient data.

The real CSV is not in git. This fixture has the same columns and coding rules
(subtype strings, ISUP grade, necrosis flags, T-stage codes, benign stage 0,
ischemia text), but every value is made up. It is generated at test time and
never written into the repository.
"""
import numpy as np
import pandas as pd

REAL_CLINICAL_PATH = 'clinical/C4KC-KiTS_Clinical-Data-updated.csv'

# Expected label counts for the synthetic cohort, used by the coding test.
SUBTYPE_COUNTS = {'clear_cell_rcc': 40, 'papillary': 10, 'chromophobe': 10}
BENIGN_COUNT = 6
MISSING_NECROSIS_COUNT = 2


def synthetic_clinical_frame(seed: int = 7) -> pd.DataFrame:
    """Return a deterministic, fully synthetic clinical table (66 patients)."""
    rng = np.random.default_rng(seed)
    rows = []
    subtypes = [s for s, n in SUBTYPE_COUNTS.items() for _ in range(n)]
    subtypes += ['oncocytoma'] * BENIGN_COUNT
    order = rng.permutation(len(subtypes))
    stages = ['1a', '1b', '2', '3a', '3b', '4']
    smoking = ['never_smoked', 'previous_smoker', 'current_smoker']
    missing_necrosis_left = MISSING_NECROSIS_COUNT
    for number, index in enumerate(order):
        subtype = subtypes[index]
        benign = subtype == 'oncocytoma'
        if benign:
            grade, necrosis, stage = np.nan, 'not_applicable', '0'
        else:
            grade = np.nan if subtype == 'chromophobe' else int(rng.integers(1, 5))
            necrosis = 'True' if rng.random() < .3 else 'False'
            if subtype == 'clear_cell_rcc' and missing_necrosis_left:
                necrosis, missing_necrosis_left = np.nan, missing_necrosis_left - 1
            stage = stages[int(rng.integers(len(stages)))]
        ischemia = rng.choice(['not_applicable', str(int(rng.integers(10, 40)))])
        rows.append({
            'patient_id': f'case_{number:05d}',
            'age_at_nephrectomy': int(rng.integers(30, 80)),
            'gender': rng.choice(['male', 'female']),
            'body_mass_index': float(np.round(rng.normal(29, 5), 1)) if rng.random() > .05 else np.nan,
            'smoking_history': rng.choice(smoking),
            'radiographic_size': float(np.round(rng.uniform(1.5, 12), 1)),
            'pathologic_size': float(np.round(rng.uniform(1.5, 12), 1)),
            'malignant': 'False' if benign else 'True',
            'tumor_histologic_subtype': subtype,
            'tumor_isup_grade': grade,
            'tumor_necrosis': necrosis,
            'pathology_t_stage': stage,
            'ischemia_time': ischemia,
        })
    return pd.DataFrame(rows)


def write_synthetic_clinical(path) -> str:
    """Write the synthetic table to ``path`` and return the path as a string."""
    synthetic_clinical_frame().to_csv(path, index=False)
    return str(path)
