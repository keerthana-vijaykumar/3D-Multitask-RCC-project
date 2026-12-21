"""Conservative covariate audit and training-only clinical transforms."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGETS = ["pathology_t_stage", "tumor_histologic_subtype", "tumor_necrosis"]
NUMERIC = ["age_at_nephrectomy", "body_mass_index", "radiographic_size"]
CATEGORICAL = ["gender"]

def read_clinical(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"patient_id": str})
    if data.patient_id.duplicated().any() or data.patient_id.isna().any():
        raise ValueError("Clinical patient IDs must be present and unique")
    for column in TARGETS:
        if column not in data:
            raise ValueError(f"Missing required column: {column}")
        data[column] = data[column].map(lambda x: str(x).strip().lower() if pd.notna(x) else None)
    return data

def audit(data: pd.DataFrame, path: str) -> pd.DataFrame:
    rows = []
    for column in data:
        if column in TARGETS:
            category, reason = "TARGET", "Prediction target; never used as an input"
        elif column == "patient_id":
            category, reason = "EXCLUDED_IDENTIFIER", "Patient matching and grouping only"
        elif column in NUMERIC + CATEGORICAL:
            category, reason = "INCLUDED_PREOPERATIVE_FEATURE", "Preoperative covariate; age at surgery approximates age at inference"
        elif column in ["pathologic_size", "tumor_isup_grade"]:
            category, reason = "EXCLUDED_POSTOPERATIVE_FEATURE", "Resected-specimen pathology; ISUP grade is distinct from pathologic T-stage"
        elif column == "malignant":
            category, reason = "EXCLUDED_DATA_LEAKAGE", "Pathology-derived malignancy reveals histology information"
        else:
            category, reason = "EXCLUDED_OTHER", "Preoperative availability not established; conservative exclusion"
        rows.append({"column": column, "classification": category, "reason": reason})
    result = pd.DataFrame(rows)
    result.to_csv(path, index=False)
    return result

def make_transformer() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ])
