"""Patient predictions and task metrics with evaluation figures."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from .clinical_features import TARGETS
from .metrics import classification_metrics, bootstrap
from .utils import write_json

@torch.no_grad()
def predict(model,loader,device):
    model.eval(); ids=[]; labels=[]; probs={task:[] for task in model.tasks}
    for batch in loader:
        outputs=model(batch["image"].to(device),batch["clinical"].to(device))
        ids.extend(batch["patient_id"]); labels.extend(batch["labels"].numpy().tolist())
        for task,logits in outputs.items():
            probs[task].extend(logits.softmax(1).cpu().numpy().tolist())
    return ids,np.asarray(labels),{t:np.asarray(p) for t,p in probs.items()}

def evaluate_predictions(ids,labels,probabilities,classes,directory,samples=1000,seed=2026):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True); report={}
    for task,p in probabilities.items():
        y=labels[:,TARGETS.index(task)]
        result=classification_metrics(y,p,classes[task])
        result["confidence_intervals"]=bootstrap(y,p,samples=samples,seed=seed) if samples else {}
        report[task]=result
        figures(y,p,classes[task],directory/task)
    write_json(directory/"metrics.json",report)
    write_json(directory/"predictions.json",{"patient_ids":ids,"labels":labels.tolist(),
                 "probabilities":{t:p.tolist() for t,p in probabilities.items()},"classes":classes})
    return report

def figures(y,p,classes,directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for i,label in enumerate(classes):
        binary=(y==i).astype(int)
        if not 0<binary.sum()<len(y):
            continue
        fpr,tpr,_=roc_curve(binary,p[:,i]); axes[0].plot(fpr,tpr,label=label)
        precision,recall,_=precision_recall_curve(binary,p[:,i]); axes[1].plot(recall,precision,label=label)
        observed,expected=calibration_curve(binary,p[:,i],n_bins=5,strategy="quantile")
        axes[2].plot(expected,observed,"o-",label=label)
    for ax,title in zip(axes,["One-vs-rest ROC","One-vs-rest PR","Calibration"]):
        ax.set_title(title)
        if ax.lines:
            ax.legend(fontsize=6)
    axes[0].set(xlabel="False positive rate",ylabel="Sensitivity")
    axes[1].set(xlabel="Recall",ylabel="Precision")
    axes[2].plot([0,1],[0,1],"k--"); axes[2].set(xlabel="Predicted probability",ylabel="Observed fraction")
    fig.tight_layout(); fig.savefig(directory/"curves.png"); plt.close(fig)
    cm=np.array(classification_metrics(y,p,classes)["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(9,8)); ax.imshow(cm,cmap="Blues")
    ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,xlabel="Predicted",ylabel="True")
    plt.setp(ax.get_xticklabels(),rotation=90)
    for (i,j),value in np.ndenumerate(cm):
        ax.text(j,i,str(value),ha="center",va="center",fontsize=7)
    fig.tight_layout(); fig.savefig(directory/"confusion_matrix.png"); plt.close(fig)
