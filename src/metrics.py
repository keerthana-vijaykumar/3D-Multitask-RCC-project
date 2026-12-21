"""Explicit undefined metrics, full-class OVR evaluation and paired patient bootstrap."""
import numpy as np
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,
                             confusion_matrix,roc_auc_score,average_precision_score,precision_recall_fscore_support,log_loss)

SUMMARY=["accuracy","balanced_accuracy","macro_f1","weighted_f1","auroc","auprc"]

def classification_metrics(y,probabilities,classes):
    y=np.asarray(y,dtype=int); p=np.asarray(probabilities,float)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-5):
        raise ValueError("Expected finite normalized class probabilities")
    p=p/p.sum(axis=1,keepdims=True)
    predicted=p.argmax(axis=1)
    labels=np.arange(len(classes)); cm=confusion_matrix(y,predicted,labels=labels)
    precision,recall,f1,support=precision_recall_fscore_support(y,predicted,labels=labels,zero_division=0)
    per_class={}; aucs=[]; aps=[]
    for i,name in enumerate(classes):
        binary=(y==i).astype(int); tn=len(y)-cm[i,:].sum()-cm[:,i].sum()+cm[i,i]
        negatives=(y!=i).sum()
        auc=float(roc_auc_score(binary,p[:,i])) if 0<binary.sum()<len(y) else None
        ap=float(average_precision_score(binary,p[:,i])) if 0<binary.sum()<len(y) else None
        if auc is not None:
            aucs.append(auc); aps.append(ap)
        per_class[name]={"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),
                         "support":int(support[i]),"specificity":float(tn/negatives) if negatives else None,
                         "auroc":auc,"auprc":ap}
    result={"accuracy":float(accuracy_score(y,predicted)),"balanced_accuracy":float(balanced_accuracy_score(y,predicted)),
            "macro_f1":float(f1_score(y,predicted,labels=labels,average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,predicted,labels=labels,average="weighted",zero_division=0)),
            "precision_macro":float(precision_score(y,predicted,labels=labels,average="macro",zero_division=0)),
            "recall_macro":float(recall_score(y,predicted,labels=labels,average="macro",zero_division=0)),
            "auroc":float(np.mean(aucs)) if aucs else None,"auprc":float(np.mean(aps)) if aps else None,
            "auroc_classes_defined":len(aucs),"class_count":len(classes),"per_class":per_class,"confusion_matrix":cm.tolist(),
            "log_loss":float(log_loss(y,p,labels=labels)),"brier_multiclass":float(np.mean(np.sum((p-np.eye(len(classes))[y])**2,axis=1)))}
    if len(classes)==2 and "true" in classes:
        positive=per_class["true"]
        result.update(positive_class="true",positive_auroc=positive["auroc"],positive_auprc=positive["auprc"],
                      sensitivity=positive["recall"],specificity=positive["specificity"])
    return result

def scalar_metrics(y,p):
    # Fast bootstrap path; returns only comparison endpoints.
    pred=p.argmax(1); labels=np.arange(p.shape[1]); auc=[]; ap=[]
    for c in labels:
        binary=(y==c).astype(int)
        if 0<binary.sum()<len(y):
            auc.append(roc_auc_score(binary,p[:,c])); ap.append(average_precision_score(binary,p[:,c]))
    present=np.unique(y)
    balanced=np.mean([np.mean(pred[y==c]==c) for c in present])
    return {"accuracy":float(np.mean(y==pred)),"balanced_accuracy":float(balanced),
            "macro_f1":float(f1_score(y,pred,labels=labels,average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,pred,labels=labels,average="weighted",zero_division=0)),
            "auroc":float(np.mean(auc)) if auc else None,"auprc":float(np.mean(ap)) if ap else None}

def bootstrap(y,first,second=None,samples=1000,seed=2026):
    y=np.asarray(y); rng=np.random.default_rng(seed)
    values={m:[] for m in SUMMARY}
    # Fixed class support for AUROC/PR: replicates missing any original class are undefined.
    expected=set(np.unique(y))
    for _ in range(samples):
        indexes=rng.integers(0,len(y),len(y)); actual=y[indexes]
        a=scalar_metrics(actual,first[indexes]); b=scalar_metrics(actual,second[indexes]) if second is not None else None
        for metric in SUMMARY:
            if metric in ["auroc","auprc"] and set(np.unique(actual))!=expected:
                continue
            if a[metric] is not None and (b is None or b[metric] is not None):
                values[metric].append(a[metric]-(b[metric] if b else 0))
    return {metric:{"lower":float(np.percentile(v,2.5)) if v else None,"upper":float(np.percentile(v,97.5)) if v else None,
                    "valid_replicates":len(v),"requested_replicates":samples} for metric,v in values.items()}
