"""Per-task L2 logistic regression on clinical, tumor and UNEST inputs with nested selection.

For each task and each existing outer fold, candidates are scored by repeated
stratified inner CV on the outer-training patients only. The clinical model is
kept unless another candidate's mean inner AUROC is at least `min_auroc_gain`
higher. The chosen model is refit on all outer-training patients and predicts
the outer-test fold once. Predictions use argmax; no thresholds are tuned.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .updated_data import BASE_CATEGORICAL, BASE_NUMERIC, CLASSES, TASKS, clinical_transformer

CLINICAL_COLUMNS = BASE_NUMERIC + BASE_CATEGORICAL + ['smoking_history']
FORBIDDEN = {'pathologic_size', 'malignant', 'ischemia_time', 'ischemia_minutes', 'ischemia_status',
             'tumor_histologic_subtype', 'tumor_isup_grade', 'tumor_necrosis', 'pathology_t_stage',
             'grade_applicability', 'necrosis_applicability', 'fold', *TASKS}
BASES = ('clinical', 'clinical_tumor', 'unest_pca')
AVERAGES = {'avg_clinical_clinical_tumor': ('clinical', 'clinical_tumor'),
            'avg_clinical_unest': ('clinical', 'unest_pca'),
            'avg_clinical_tumor_unest': ('clinical_tumor', 'unest_pca'),
            'avg_all': ('clinical', 'clinical_tumor', 'unest_pca')}
DEFAULTS = {'C': 0.1, 'pca_components': 20, 'inner_folds': 5, 'inner_repeats': 3, 'min_auroc_gain': 0.02}


def tumor_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith('tf_')]


def unest_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith('unest_')]


def check_inputs(columns) -> None:
    """Refuse any postoperative, outcome-proxy or target column as a model input."""
    bad = sorted(set(columns) & FORBIDDEN)
    if bad:
        raise ValueError(f'Forbidden model inputs: {bad}')


def candidates(frame: pd.DataFrame) -> list[str]:
    """Base and averaged candidates available for the given feature table."""
    bases = ['clinical']
    if tumor_columns(frame):
        bases.append('clinical_tumor')
    if unest_columns(frame):
        bases.append('unest_pca')
    return bases + [name for name, parts in AVERAGES.items() if set(parts) <= set(bases)]


def build(name: str, frame: pd.DataFrame, n_train: int, config: dict) -> tuple[Pipeline, list[str]]:
    """Unfitted pipeline and its input columns. Every transform is fit inside the pipeline."""
    cfg = {**DEFAULTS, **config}
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('scale', StandardScaler())])
    if name == 'clinical':
        columns, prep = CLINICAL_COLUMNS, clinical_transformer('primary')
    elif name == 'clinical_tumor':
        columns = CLINICAL_COLUMNS + tumor_columns(frame)
        prep = ColumnTransformer([('clinical', clinical_transformer('primary'), CLINICAL_COLUMNS),
                                  ('tumor', numeric, tumor_columns(frame))])
    elif name == 'unest_pca':
        columns = unest_columns(frame)
        components = max(1, min(cfg['pca_components'], n_train - 1, len(columns)))
        prep = Pipeline([('scale', StandardScaler()), ('pca', PCA(n_components=components, whiten=True, random_state=0))])
    else:
        raise ValueError(f'Unknown base model: {name}')
    check_inputs(columns)
    # scikit-learn 1.10 replaced C with alpha = 1/C; use whichever the installed version supports.
    strength = {'alpha': 1 / cfg['C']} if 'alpha' in LogisticRegression().get_params() else {'C': cfg['C']}
    model = LogisticRegression(**strength, class_weight='balanced', max_iter=5000)
    return Pipeline([('prep', prep), ('model', model)]), list(columns)


def fit_members(name: str, train: pd.DataFrame, y: np.ndarray, config: dict) -> list[tuple[Pipeline, list[str]]]:
    """Fitted (pipeline, input columns) for each base model of a candidate, on train only."""
    members = []
    for part in AVERAGES.get(name, (name,)):
        pipeline, columns = build(part, train, len(train), config)
        members.append((pipeline.fit(train[columns], y), columns))
    return members


def predict_members(members, test: pd.DataFrame, task: str) -> np.ndarray:
    """Average class probabilities of fitted members; classes unseen in training get 0."""
    outputs = []
    for pipeline, columns in members:
        probabilities = np.zeros((len(test), len(CLASSES[task])))
        probabilities[:, pipeline.classes_] = pipeline.predict_proba(test[columns])
        outputs.append(probabilities)
    return np.mean(outputs, axis=0)


def fit_predict(name: str, train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, task: str,
                config: dict) -> np.ndarray:
    """Fit one base or averaged candidate on train only; class probabilities for test."""
    return predict_members(fit_members(name, train, y, config), test, task)


def macro_auroc(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean one-vs-rest AUROC over classes that have both positives and negatives."""
    scores = [roc_auc_score(y == c, probabilities[:, c]) for c in range(probabilities.shape[1])
              if 0 < (y == c).sum() < len(y)]
    return float(np.mean(scores)) if scores else float('nan')


def inner_scores(train: pd.DataFrame, y: np.ndarray, task: str, names: list[str], config: dict,
                 seed: int) -> dict:
    """Mean over repeats of pooled inner-CV AUROC for each candidate."""
    cfg = {**DEFAULTS, **config}
    smallest = int(np.bincount(y).min()) if len(np.unique(y)) > 1 else 0
    splits = min(cfg['inner_folds'], smallest)
    if splits < 2:
        return {name: float('nan') for name in names}
    bases = sorted({p for n in names for p in AVERAGES.get(n, (n,))})
    results = {name: [] for name in names}
    for repeat in range(cfg['inner_repeats']):
        pooled = {b: np.zeros((len(y), len(CLASSES[task]))) for b in bases}
        folds = StratifiedKFold(splits, shuffle=True, random_state=seed + repeat)
        for fit_rows, held_rows in folds.split(train, y):
            for b in bases:
                pooled[b][held_rows] = fit_predict(b, train.iloc[fit_rows], y[fit_rows], train.iloc[held_rows],
                                                   task, config)
        for name in names:
            p = np.mean([pooled[b] for b in AVERAGES[name]], axis=0) if name in AVERAGES else pooled[name]
            results[name].append(macro_auroc(y, p))
    return {name: float(np.mean(v)) for name, v in results.items()}


def choose(scores: dict, min_gain: float) -> str:
    """Best candidate by inner AUROC, but clinical unless the gain is at least min_gain."""
    valid = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not valid or 'clinical' not in valid:
        return 'clinical'
    best = max(valid, key=valid.get)
    return best if valid[best] - valid['clinical'] >= min_gain else 'clinical'


def nested_predictions(frame: pd.DataFrame, config: dict, seed: int, tasks=TASKS):
    """Out-of-fold probabilities per task over the existing outer folds, plus the selection log.

    ``frame`` holds one row per patient with ``fold``, the task labels (-1 = masked)
    and the input columns. Only outer-training rows with an observed label are used
    for inner CV and fitting; outer-test labels are never read.
    """
    names = candidates(frame)
    check_inputs([c for n in names if n not in AVERAGES for c in build(n, frame, 10, config)[1]])
    gain = {**DEFAULTS, **config}['min_auroc_gain']
    probabilities = {t: np.full((len(frame), len(CLASSES[t])), np.nan) for t in tasks}
    log = []
    for fold in sorted(frame.fold.unique()):
        test = (frame.fold == fold).to_numpy()
        for task in tasks:
            labels = frame[task].to_numpy(int)
            train = (~test) & (labels >= 0)
            scores = inner_scores(frame[train], labels[train], task, names, config, seed + 1000 * int(fold))
            chosen = choose(scores, gain)
            probabilities[task][test] = fit_predict(chosen, frame[train], labels[train], frame[test], task, config)
            log.append({'task': task, 'fold': int(fold), 'chosen': chosen, 'train_n': int(train.sum()),
                        **{f'inner_auroc_{k}': v for k, v in scores.items()}})
    return probabilities, pd.DataFrame(log)


def final_model(frame: pd.DataFrame, task: str, config: dict, seed: int) -> dict:
    """Model for new patients: chosen by repeated CV over all labelled patients, refit on all of them.

    The outer folds play no part here: the choice uses fresh stratified splits,
    so no outer-fold score can influence it.
    """
    names = candidates(frame)
    labels = frame[task].to_numpy(int)
    observed = labels >= 0
    scores = inner_scores(frame[observed], labels[observed], task, names, config, seed)
    chosen = choose(scores, {**DEFAULTS, **config}['min_auroc_gain'])
    members = fit_members(chosen, frame[observed], labels[observed], config)
    return {'task': task, 'chosen': chosen, 'members': members, 'classes': CLASSES[task],
            'cv_auroc': scores, 'train_n': int(observed.sum())}


def coefficients(frame: pd.DataFrame, task: str, config: dict) -> pd.DataFrame:
    """Standardized clinical + tumor logistic-regression weights, averaged over the outer folds.

    Each outer fold refits the clinical + tumor model on its outer-training
    patients. Inputs are standardized (numeric) or one-hot, so weights are on a
    comparable scale. Weights describe associations in this cohort, not causes.
    """
    labels = frame[task].to_numpy(int)
    rows = []
    for fold in sorted(frame.fold.unique()):
        train = (frame.fold != fold).to_numpy() & (labels >= 0)
        (pipeline, _), = fit_members('clinical_tumor', frame[train], labels[train], config)
        names = [n.split('__')[-1] for n in pipeline.named_steps['prep'].get_feature_names_out()]
        weights = pipeline.named_steps['model'].coef_
        classes = pipeline.named_steps['model'].classes_
        if len(CLASSES[task]) == 2:  # one row of weights, toward the positive class
            per_class = {CLASSES[task][1]: weights[0]}
        else:
            per_class = {CLASSES[task][c]: weights[i] for i, c in enumerate(classes)}
        for label, values in per_class.items():
            rows += [{'fold': int(fold), 'class': label, 'feature': n, 'weight': float(w)} for n, w in zip(names, values)]
    long = pd.DataFrame(rows)
    summary = long.groupby(['class', 'feature']).weight.agg(['mean', 'std', 'count']).reset_index()
    summary['abs_mean'] = summary['mean'].abs()
    summary['kind'] = np.where(summary.feature.str.startswith('tf_'), 'tumor', 'clinical')
    summary.insert(0, 'task', task)
    return summary.rename(columns={'mean': 'mean_weight', 'std': 'sd_over_folds', 'count': 'folds'}) \
        .sort_values(['class', 'abs_mean'], ascending=[True, False]).reset_index(drop=True)
