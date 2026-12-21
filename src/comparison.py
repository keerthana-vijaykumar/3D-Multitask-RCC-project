"""Complete OOF aggregation and paired multitask/single-task comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .clinical_features import TARGETS
from .metrics import classification_metrics, bootstrap, scalar_metrics, SUMMARY
from .evaluator import evaluate_predictions
from .utils import write_json

def aggregate(root: Path,task: str,expected_folds: int):
    paths=sorted(root.glob("fold_*/test/predictions.json"))
    if len(paths)!=expected_folds:
        raise ValueError(f"Expected {expected_folds} completed folds at {root}, found {len(paths)}")
    ids=[]; labels=[]; probs=[]; classes=None; signature=None
    for path in paths:
        fold_dir=path.parent.parent
        if not (fold_dir/"completion.json").exists():
            raise ValueError(f"Incomplete fold {fold_dir}")
        config=json.loads((fold_dir/"config.json").read_text())
        splits=pd.read_csv(fold_dir/"splits.csv")
        current={"config":config,"cohort_folds":splits[["patient_id","fold"]].sort_values("patient_id").to_dict("records")}
        if signature is not None and current!=signature:
            raise ValueError("Inconsistent fold configuration or cohort")
        signature=current
        data=json.loads(path.read_text())
        if classes is not None and classes!=data["classes"]:
            raise ValueError("Inconsistent label vocabulary")
        classes=data["classes"]
        ids.extend(data["patient_ids"]); labels.extend(data["labels"]); probs.extend(data["probabilities"][task])
        expected=set(splits.loc[splits.partition=="test","patient_id"])
        if set(data["patient_ids"])!=expected:
            raise ValueError("Predictions do not match outer test set")
    if len(set(ids))!=len(ids) or set(ids)!=set(x["patient_id"] for x in signature["cohort_folds"]):
        raise ValueError("OOF patients missing or repeated")
    order=np.argsort(ids)
    return np.array(ids)[order].tolist(),np.array(labels)[order],np.array(probs)[order],classes,signature

def compare(multitask_root,single_root,output,folds=5,samples=1000,seed=2026):
    output=Path(output); output.mkdir(parents=True,exist_ok=True); rows=[]
    for task in TARGETS:
        a=aggregate(Path(multitask_root)/"multitask",task,folds)
        b=aggregate(Path(single_root)/task,task,folds)
        ids,y,multi,classes,signature=a
        if ids!=b[0] or not np.array_equal(y,b[1]) or classes!=b[3] or signature!=b[4]:
            raise ValueError("Comparison requires identical patients, labels, folds, preprocessing and hyperparameters")
        single=b[2]; actual=y[:,TARGETS.index(task)]
        differences=bootstrap(actual,multi,single,samples,seed)
        for model,probability in [("multitask",multi),("single_task",single)]:
            evaluate_predictions(ids,y,{task:probability},classes,output/model/task,samples,seed)
        m,s=scalar_metrics(actual,multi),scalar_metrics(actual,single)
        for metric in SUMMARY:
            ci=differences[metric]
            rows.append({"task":task,"metric":metric,"single_task":s[metric],"multitask":m[metric],
                         "difference":m[metric]-s[metric] if m[metric] is not None and s[metric] is not None else None,
                         "ci_lower":ci["lower"],"ci_upper":ci["upper"],"valid_bootstraps":ci["valid_replicates"],
                         "n":len(ids)})
    pd.DataFrame(rows).to_csv(output/"model_comparison.csv",index=False)
    write_json(output/"comparison_notes.json",{"bootstrap":"paired patient-level OOF resampling; fixed models; no retraining",
               "limitations":["CI does not capture all training or fold-selection variability.",
                              "Rare-class absent bootstrap replicates excluded for macro AUROC/AUPRC.",
                              "Multiple endpoints are exploratory; no multiplicity correction.",
                              "A positive point estimate alone does not establish superiority."]})
    return rows
