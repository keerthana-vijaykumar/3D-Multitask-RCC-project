"""Reproduce verified, held-out renal study figures without fitting models.
Run: python -m scripts.plot_completed_results
"""
import argparse,hashlib,json,shutil,textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import src  # Set a writable matplotlib cache before importing pyplot.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from sklearn.metrics import roc_curve,precision_recall_curve
from src.updated_data import TASKS,CLASSES,clinical_labels
from src.updated_report import aggregate_updated,compare_oof
from src.metrics import classification_metrics,SUMMARY
from src.utils import fingerprint,write_json

TITLES={'subtype':'Histologic subtype','grade':'WHO/ISUP grade','necrosis':'Tumor necrosis','stage':'Pathological T-stage'}
NAMES={'clear_cell_rcc':'Clear-cell','papillary':'Papillary','chromophobe':'Chromophobe','low_1_2':'Grade 1–2','high_3_4':'Grade 3–4','absent':'Absent','present':'Present','pT1_pT2':'pT1–2','pT3_pT4':'pT3–4'}
COLORS={'unest_frozen':'#0072B2','resnet18':'#D55E00','clinical_only':'#009E73'}
MODELS=['unest_frozen','resnet18','clinical_only']

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',default='outputs/updated_four_task/runs/updated_four_task_01');parser.add_argument('--out',default='plots');parser.add_argument('--reuse-verified-bootstrap',action='store_true',help='Reuse the already recomputed intervals only if all nonscript source hashes match');args=parser.parse_args()
    run=Path(args.run);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);tables=out/'tables';tables.mkdir(exist_ok=True)
    config=json.loads((run/'config.json').read_text());cohort=Path(config['output_dir']);records=pd.read_csv(cohort/'dataset_manifest.csv').sort_values('patient_id').reset_index(drop=True)
    clinical=clinical_labels(config).set_index('patient_id').loc[records.patient_id]
    assert np.array_equal(clinical[TASKS].to_numpy(int),records[TASKS].to_numpy(int)),'Clinical source labels differ'
    split=pd.read_csv(cohort/'splits.csv').set_index('patient_id').loc[records.patient_id]
    assert np.array_equal(split.fold,records.fold)
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'figure.titlesize':15,'pdf.fonttype':42,'savefig.dpi':300})
    sources={};cache={};metrics={};rows=[];cmrows=[];countrows=[];foldrows=[];curverows=[];manifest=[];limitations=[]
    def track(path):sources[str(path)]=fingerprint(path)
    for path in [run/'config.json',Path(config['clinical_path']),cohort/'dataset_manifest.csv',cohort/'splits.csv',Path(__file__)]:track(path)
    for path in sorted((run/'evaluation').glob('*/*/*/predictions.json')):
        b,v,name=path.relative_to(run/'evaluation').parts[:3];key=(b,v,name)
        data=json.loads(path.read_text());a=aggregate_updated(run/b/v/name,records,5);assert a is not None
        assert a[0]==data['patient_ids'] and np.array_equal(a[1],data['labels'])
        assert all(np.allclose(a[2][t],data['probabilities'][t],rtol=0,atol=1e-12) for t in a[2])
        signature=hashlib.sha256(json.dumps({'ids':a[0],'labels':a[1].tolist(),'p':{t:p.tolist() for t,p in a[2].items()}},sort_keys=True).encode()).hexdigest()
        assert json.loads((path.parent/'provenance.json').read_text())['prediction_sha256']==signature
        m=json.loads((path.parent/'metrics.json').read_text());cache[key]=a;metrics[key]=m
        for p in [path,path.parent/'metrics.json',path.parent/'provenance.json']:track(p)
        for f in range(5):
            folder=run/b/v/name/f'fold_{f}';fd=json.loads((folder/'test/predictions.json').read_text());sp=pd.read_csv(folder/'splits.csv')
            ids=sp.loc[sp.partition=='test','patient_id'].tolist();assert set(ids)==set(fd['patient_ids'])==set(records.loc[records.fold==f,'patient_id'])
            assert set(sp.loc[sp.partition=='validation','patient_id'])==set(records.loc[records.fold==(f+1)%5,'patient_id'])
            assert set(sp.loc[sp.partition=='train','patient_id'])==set(records.loc[~records.fold.isin([f,(f+1)%5]),'patient_id'])
            for p in [folder/'test/predictions.json',folder/'splits.csv',folder/'completion.json']:track(p)
            for t,p in fd['probabilities'].items():
                y=np.array(fd['labels'])[:,TASKS.index(t)];valid=y>=0;y=y[valid];p=np.array(p)[valid];fm=classification_metrics(y,p,CLASSES[t])
                for metric in ['macro_f1','balanced_accuracy','auroc']:foldrows.append(dict(backbone=b,variant=v,model=name,fold=f,task=t,metric=metric,value=fm[metric],valid_n=len(y)))
                for c,label in enumerate(CLASSES[t]):foldrows.append(dict(backbone=b,variant=v,model=name,fold=f,task=t,metric='recall_'+label,value=fm['per_class'][label]['recall'] if (y==c).any() else None,valid_n=len(y),support=int((y==c).sum())))
        for t,pall in a[2].items():
            yall=a[1][:,TASKS.index(t)];valid=yall>=0;y=yall[valid];p=pall[valid];pred=p.argmax(1);actual=classification_metrics(y,p,CLASSES[t]);assert sum(map(sum,actual['confusion_matrix']))==len(y)
            for metric in SUMMARY:assert np.isclose(actual[metric],m[t][metric],atol=1e-10)
            for i,pid in enumerate(a[0]):
                row=dict(backbone=b,variant=v,model=name,task=t,patient_id=pid,fold=int(records.iloc[i].fold),valid_label=bool(valid[i]),true_code=int(yall[i]),true_label=CLASSES[t][yall[i]] if valid[i] else 'MASKED',predicted_label=CLASSES[t][int(pall[i].argmax())])
                row.update({f'prob_{label}':float(pall[i,c]) for c,label in enumerate(CLASSES[t])});rows.append(row)
            cm=np.array(actual['confusion_matrix']).T
            for pc in range(len(CLASSES[t])):
                for tc in range(len(CLASSES[t])):cmrows.append(dict(backbone=b,variant=v,model=name,task=t,true_label=CLASSES[t][tc],predicted_label=CLASSES[t][pc],count=int(cm[pc,tc]),percent_of_true=100*cm[pc,tc]/(y==tc).sum()))
            for c,label in enumerate(CLASSES[t]):
                positive=y==c;called=pred==c;counts=[int((positive&called).sum()),int((~positive&~called).sum()),int((~positive&called).sum()),int((positive&~called).sum())];assert sum(counts)==len(y)
                countrows.append(dict(backbone=b,variant=v,model=name,task=t,positive_class=label,TP=counts[0],TN=counts[1],FP=counts[2],FN=counts[3],valid_n=len(y)))
    pdf=PdfPages(out/'all_results.pdf')
    def save(fig,name,caption=''):
        fig.suptitle(textwrap.fill(caption or name.replace('_',' '),width=int(fig.get_figwidth()*9)));fig.tight_layout(rect=[0,.02,1,.95]);fig.savefig(out/f'{name}.png',dpi=300);fig.savefig(out/f'{name}.pdf');pdf.savefig(fig);plt.close(fig);manifest.append(dict(name=name,caption=caption));print('Saved',name,flush=True)
    def panel():return plt.subplots(2,2,figsize=(13,10))
    labels=[]
    for fold in [-1,*range(5)]:
        d=records if fold==-1 else records.loc[records.fold==fold]
        for t in TASKS:
            for code,label in [*enumerate(CLASSES[t]),(-1,'MASKED')]:labels.append(dict(fold='overall' if fold==-1 else str(fold+1),task=t,label=label,count=int((d[t]==code).sum()),percent=100*(d[t]==code).mean(),cohort_n=len(d)))
    labeldf=pd.DataFrame(labels)
    for f in ['overall',*[str(i) for i in range(1,6)]]:
        fig,axes=panel()
        for t,ax in zip(TASKS,axes.flat):
            d=labeldf.loc[(labeldf.fold==f)&(labeldf.task==t)];bars=ax.bar(range(len(d)),d['count'],color=['#0072B2']*(len(d)-1)+['#999999']);ax.set_xticks(range(len(d)),[NAMES.get(x,x) for x in d.label],rotation=15);ax.set_title(TITLES[t]);ax.set_ylabel('Patients');ax.set_ylim(0,max(d['count'])*1.25+1)
            for bar,n,p in zip(bars,d['count'],d.percent):ax.text(bar.get_x()+bar.get_width()/2,n,f'{n}\n({p:.1f}%)',ha='center',va='bottom',fontsize=9)
        save(fig,'labels_'+f,f'Label distribution: {f if f=="overall" else "fold "+f} (percent of all patients; masked separate)')
    profiles=[(b,'multitask') for b in MODELS]+[(b,'single_task') for b in MODELS[:2]]
    for b,mode in profiles:
        prefix=f'{b}_{mode}'
        # Different single-task checkpoints provide the corresponding endpoint panels.
        def key(t):return (b,'primary',t if mode=='single_task' else 'multitask')
        for kind in ['roc','precision_recall','confusion_frequency','confusion_error_type','error_rates','outcome_counts']:
            fig,axes=panel()
            for t,ax in zip(TASKS,axes.flat):
                a=cache[key(t)];y=a[1][:,TASKS.index(t)];valid=y>=0;y=y[valid];p=a[2][t][valid];pred=p.argmax(1);m=metrics[key(t)][t];names=[NAMES[c] for c in CLASSES[t]]
                ax.set_title(f'{TITLES[t]} (N={len(y)})')
                if kind in ['roc','precision_recall']:
                    classes=range(len(names)) if t=='subtype' else [1]
                    for c in classes:
                        yy=(y==c).astype(int);color=plt.get_cmap('tab10')(c)
                        if kind=='roc':
                            x,z,thresholds=roc_curve(yy,p[:,c]);value=m['per_class'][CLASSES[t][c]]['auroc'];ax.plot(x,z,label=f'{names[c]}: AUC {value:.3f}',color=color)
                        else:
                            precision,recall,thresholds=precision_recall_curve(yy,p[:,c]);x,z=recall,precision;value=m['per_class'][CLASSES[t][c]]['auprc'];ax.plot(x,z,label=f'{names[c]}: AP {value:.3f}',color=color);ax.axhline(yy.mean(),ls=':',color=color,label=f'{names[c]} prevalence {yy.mean():.2f}')
                        for xx,zz in zip(x,z):curverows.append(dict(backbone=b,model=mode,task=t,curve=kind,positive_class=CLASSES[t][c],x=float(xx),y=float(zz)))
                    if kind=='roc':
                        ax.plot([0,1],[0,1],'--',color='gray');ci=m['confidence_intervals']['auroc'];ax.text(.98,.03,f'{"Macro OVR " if t=="subtype" else ""}AUC {m["auroc"]:.3f}\n95% CI {ci["lower"]:.3f}–{ci["upper"]:.3f}',transform=ax.transAxes,ha='right',fontsize=9);ax.set(xlabel='False-positive rate',ylabel='True-positive rate')
                    else:ax.set(xlabel='Recall',ylabel='Precision')
                    ax.set_xlim(0,1);ax.set_ylim(0,1.03);ax.legend(fontsize=8,loc='upper left' if kind=='roc' else 'best')
                elif kind.startswith('confusion'):
                    cm=np.array(m['confusion_matrix']).T;percent=cm/cm.sum(axis=0,keepdims=True)*100
                    if kind=='confusion_frequency':im=ax.imshow(percent,cmap='YlOrRd',vmin=0,vmax=100);fig.colorbar(im,ax=ax,label='% within true class',shrink=.7)
                    else:
                        codes=np.ones_like(cm);np.fill_diagonal(codes,0)
                        if t!='subtype':codes[1,0]=1;codes[0,1]=2
                        ax.imshow(codes,cmap=ListedColormap(['#A8D5BA','#FFD18A','#F3A6A6']),vmin=0,vmax=2)
                    for pc in range(len(names)):
                        for tc in range(len(names)):
                            label=('TN' if pc==tc==0 else 'TP' if pc==tc==1 else 'FP' if pc==1 else 'FN') if t!='subtype' else ('Correct' if pc==tc else 'Error')
                            ax.text(tc,pc,f'{cm[pc,tc]} ({percent[pc,tc]:.1f}%)\n{label}',ha='center',va='center',fontsize=9)
                    ax.set(xticks=range(len(names)),yticks=range(len(names)),xticklabels=names,yticklabels=names,xlabel='TRUE label',ylabel='PREDICTED label');ax.tick_params(axis='x',rotation=15)
                elif kind=='error_rates':
                    vals=[1-m['per_class'][c]['recall'] for c in CLASSES[t]];bars=ax.bar(names,vals,color=COLORS[b]);ax.set_ylim(0,1.15);ax.set_ylabel('Misclassification rate within true class')
                    for bar,v,c in zip(bars,vals,CLASSES[t]):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.1%}\nn={m["per_class"][c]["support"]}',ha='center',va='bottom')
                else:
                    dd=pd.DataFrame(countrows);dd=dd.loc[(dd.backbone==b)&(dd.variant=='primary')&(dd.model==(t if mode=='single_task' else mode))&(dd.task==t)]
                    if t!='subtype':dd=dd.iloc[[1]]
                    x=np.arange(len(dd));width=.18
                    for i,(col,color) in enumerate(zip(['TP','TN','FP','FN'],['#0072B2','#009E73','#E69F00','#CC79A7'])):
                        bars=ax.bar(x+(i-1.5)*width,dd[col],width,label=col,color=color);ax.bar_label(bars,fontsize=8)
                    ax.set_xticks(x,[NAMES[c] for c in dd.positive_class]);ax.set_ylabel('Patients');ax.legend(ncol=4,fontsize=8);ax.margins(y=.22)
            note='Error types, not validated clinical risk; columns normalize true classes' if kind=='confusion_error_type' else 'held-out predictions; argmax decision; masked labels excluded'
            save(fig,prefix+'_'+kind,f'{b} / {mode}: {kind.replace("_"," ")} — {note}')
    for b in MODELS[:2]:
        fig,axes=plt.subplots(5,2,figsize=(14,17))
        for f in range(5):
            path=run/b/'primary/multitask'/f'fold_{f}/training_metrics.csv';track(path);h=pd.read_csv(path)
            for t in TASKS:axes[f,0].plot(h.epoch+1,h[t+'_loss'],label=TITLES[t])
            axes[f,0].set_title(f'Fold {f+1}: task training losses');axes[f,0].set_ylabel('Loss');axes[f,0].legend(fontsize=8)
            axes[f,1].plot(h.epoch+1,h.validation_macro_f1,color=COLORS[b]);axes[f,1].set_title(f'Fold {f+1}: validation mean task macro-F1');axes[f,1].set_ylim(0,1)
            for ax in axes[f]:ax.set_xlabel('Epoch')
        save(fig,b+'_training_errors',f'{b}: training and validation only; task loss scales may differ')
    foldframe=pd.DataFrame(foldrows)
    for metric in ['macro_f1','balanced_accuracy','auroc','per_class_recall']:
        fig,axes=panel()
        for t,ax in zip(TASKS,axes.flat):
            for b in MODELS:
                d=foldframe.loc[(foldframe.backbone==b)&(foldframe.variant=='primary')&(foldframe.model=='multitask')&(foldframe.task==t)]
                names= ['recall_'+c for c in CLASSES[t]] if metric=='per_class_recall' else [metric]
                for j,mname in enumerate(names):
                    q=d.loc[d.metric==mname].sort_values('fold');ax.plot(q.fold+1,q.value,marker='o',ls=['-','--',':'][j],color=COLORS[b],label=f'{b} {mname.replace("recall_", "")} {q.value.mean():.2f}±{q.value.std(ddof=1):.2f}')
            ax.set(title=TITLES[t],xlabel='Outer-test fold',ylabel=metric,xticks=range(1,6),ylim=(-.03,1.05));ax.legend(fontsize=6 if metric=='per_class_recall' else 8)
        save(fig,'foldwise_'+metric,'Five outer-test folds: '+metric+' (legend mean ± fold SD, not CI)')
    for metric in ['macro_f1','balanced_accuracy','auroc','minority_recall']:
        fig,axes=panel()
        for t,ax in zip(TASKS,axes.flat):
            x=np.arange(2);width=.25
            for j,(mode,label) in enumerate([('multitask','Multitask'),('single_task','Single-task')]):
                vals=[]
                for b in MODELS[:2]:
                    m=metrics[(b,'primary',t if mode=='single_task' else mode)][t]
                    vals.append(np.mean([m['per_class'][c]['recall'] for c in (CLASSES[t][1:] if t=='subtype' else [CLASSES[t][1]])]) if metric=='minority_recall' else m[metric])
                bars=ax.bar(x+(j-.5)*width,vals,width,label=label,color=['#0072B2','#E69F00'][j]);ax.bar_label(bars,fmt='%.3f',fontsize=9)
            cm=metrics[('clinical_only','primary','multitask')][t];ref=np.mean([cm['per_class'][c]['recall'] for c in CLASSES[t][1:]]) if metric=='minority_recall' else cm[metric]
            ax.axhline(ref,color=COLORS['clinical_only'],ls=':',label=f'Clinical-only {ref:.3f}');ax.set(title=TITLES[t],xticks=x,xticklabels=MODELS[:2],ylim=(0,1.12),ylabel=metric);ax.legend(fontsize=8)
        save(fig,'multitask_vs_single_'+metric,'Matched multitask vs single-task: '+metric+(' (subtype: mean papillary/chromophobe recall)' if metric=='minority_recall' else ''))
    # Saved bootstrap intervals are accepted only after verifying their underlying OOF predictions.
    ciframes=[]
    for (b,v,name),mm in metrics.items():
        for t,m in mm.items():
            for metric,ci in m.get('confidence_intervals',{}).items():ciframes.append(dict(backbone=b,variant=v,model=name,task=t,metric=metric,value=m[metric],**ci))
    cidf=pd.DataFrame(ciframes)
    for metric in ['macro_f1','balanced_accuracy','auroc']:
        fig,axes=panel()
        for t,ax in zip(TASKS,axes.flat):
            for i,b in enumerate(MODELS):
                q=cidf.loc[(cidf.backbone==b)&(cidf.variant=='primary')&(cidf.model=='multitask')&(cidf.task==t)&(cidf.metric==metric)].iloc[0]
                ax.hlines(i,q.lower,q.upper,color=COLORS[b],lw=2);ax.plot(q.value,i,'o',color=COLORS[b]);ax.text(q.upper+.01,i,f'{q.value:.3f} [{q.lower:.3f}, {q.upper:.3f}]',fontsize=8,va='center')
            ax.set(title=TITLES[t],yticks=range(3),yticklabels=MODELS,xlim=(0,1.25),xlabel=metric+' (95% patient bootstrap CI)',ylim=(-.6,2.6))
        save(fig,'bootstrap_ci_'+metric,'Primary models: '+metric+'; 1,000 patient resamples, fitted models fixed')
    comparisons=pd.read_csv(run/'model_comparison.csv');track(run/'model_comparison.csv')
    # Verify stored paired differences and percentile intervals against the actual saved predictions.
    if args.reuse_verified_bootstrap:
        prior=json.loads((out/'provenance.json').read_text());assert prior['checks']['paired_primary_intervals_recomputed']
        for path,digest in prior['source_sha256'].items():
            if not path.endswith('plot_completed_results.py'):assert fingerprint(path)==digest,path
    else:
        for b in MODELS[:2]:
            for t in TASKS:
                a=cache[(b,'primary','multitask')];other=cache[(b,'primary',t)];expected=compare_oof(a,other,t,1000,config['seed'])
                for row in expected:
                    q=comparisons.loc[(comparisons.backbone==b)&(comparisons.comparison=='multitask_minus_single')&(comparisons.task==t)&(comparisons.metric==row['metric'])].iloc[0]
                    for col in ['first','second','difference','ci_lower','ci_upper','valid_bootstraps','valid_n']:assert np.isclose(float(q[col]),float(row[col]),atol=1e-10)
        for t in TASKS:
            expected=compare_oof(cache[('resnet18','primary','multitask')],cache[('unest_frozen','primary','multitask')],t,1000,config['seed'])
            for row in expected:
                q=comparisons.loc[(comparisons.backbone=='between_backbones')&(comparisons.task==t)&(comparisons.metric==row['metric'])].iloc[0]
                for col in ['difference','ci_lower','ci_upper']:assert np.isclose(q[col],row[col],atol=1e-10)
    def forest(frame,metric,name,title):
        fig,axes=panel()
        for t,ax in zip(TASKS,axes.flat):
            d=frame.loc[(frame.task==t)&(frame.metric==metric)].reset_index(drop=True)
            for i,row in d.iterrows():ax.hlines(i,row.ci_lower,row.ci_upper,color='#0072B2',lw=2);ax.plot(row.difference,i,'o',color='#0072B2')
            ax.axvline(0,color='gray',ls='--');ax.set(title=TITLES[t],yticks=range(len(d)),yticklabels=[r.backbone+'\n'+r.comparison.replace('_',' ') for r in d.itertuples()],xlabel='First minus second; 95% paired CI');ax.tick_params(axis='y',labelsize=8);ax.margins(y=.25)
        save(fig,name,title)
    for metric in ['macro_f1','balanced_accuracy','auroc']:forest(comparisons,metric,'paired_'+metric,'Paired patient bootstrap: '+metric+' (exploratory; no multiplicity correction)')
    ablation=pd.read_csv(run/'feature_ablation_comparison.csv');track(run/'feature_ablation_comparison.csv')
    for metric in ['macro_f1','auroc']:
        forest(ablation.loc[ablation.comparison!='postoperative_minus_preoperative'],metric,'preoperative_ablations_'+metric,'Preoperative feature ablations: '+metric+'; saved exploratory paired intervals')
        forest(ablation.loc[ablation.comparison=='postoperative_minus_preoperative'],metric,'POSTOPERATIVE_exploratory_'+metric,'EXPLORATORY POSTOPERATIVE ischemia minus preoperative: '+metric)
    # Use only maps already generated from primary fold-zero outer-test patients.
    for b in MODELS[:2]:
        directory=run/'explainability'/b;summary=json.loads((directory/'attention_summary.json').read_text());pid=summary['patient_id'];record=records.set_index('patient_id').loc[pid];assert record.fold==0
        volume=np.load(record.volume_path);track(Path(record.volume_path));track(directory/'attention_summary.json');image=volume[0];tumor=volume[1]>.5;center=np.median(np.argwhere(tumor),axis=0).astype(int);slice_index=int(center[2]);ct=image[:,:,slice_index].T;seg=tumor[:,:,slice_index].T
        fig,axes=plt.subplots(4,3,figsize=(12,16));a=cache[(b,'primary','multitask')];i=a[0].index(pid)
        for row,t in enumerate(TASKS):
            path=directory/f'{t}_gradcam.npz'
            if not path.exists():
                limitations.append(f'{b} {t}: no existing Grad-CAM for {pid}')
                for ax in axes[row]:ax.text(.5,.5,'No available map',ha='center');ax.axis('off')
                continue
            track(path)
            with np.load(path) as h:
                assert str(h['patient_id'])==pid;heat=h['heatmap'];assert heat.shape==image.shape and np.isfinite(heat).all();pred=str(h['predicted_class'])
            probabilities=a[2][t][i];called=int(probabilities.argmax());assert pred==CLASSES[t][called]
            y=int(record[t]);truth=CLASSES[t][y] if y>=0 else 'MASKED'
            for ax in axes[row]:ax.imshow(ct,cmap='gray',vmin=0,vmax=1,origin='lower');ax.axis('off')
            axes[row,1].imshow(np.ma.masked_where(~seg,seg),cmap=ListedColormap(['#00CED1']),alpha=.4,origin='lower',vmin=0,vmax=1)
            im=axes[row,2].imshow(heat[:,:,slice_index].T,cmap='inferno',vmin=0,vmax=1,alpha=.55,origin='lower');fig.colorbar(im,ax=axes[row,2],shrink=.65,label='Relative Grad-CAM [0,1]')
            for col,name in enumerate(['A. Original CT','B. Tumor segmentation','C. Grad-CAM overlay']):axes[row,col].set_title(name,fontsize=11)
            axes[row,0].set_title(f'A. Original CT\n{TITLES[t]}: true {NAMES.get(truth,truth)}\npredicted {NAMES[pred]} (p={probabilities[called]:.3f})',fontsize=9)
        save(fig,b+'_explainability',f'{b}: {pid}, held-out fold 1, tumor-center axial model-grid slice {slice_index}; maps do not prove hallucination or causality')
        limitations.append(f'{b} heatmaps reuse the available fold-zero example {pid}; not selected to represent the cohort or to cover all error types. CT is windowed normalized model-grid data, not raw full-field CT. Heatmap scale is normalized per map, not comparable attribution magnitude.')
    pdf.close()
    histories=[]
    for b in MODELS[:2]:
        for f in range(5):
            h=pd.read_csv(run/b/'primary/multitask'/f'fold_{f}/training_metrics.csv');h.insert(0,'fold',f);h.insert(0,'backbone',b);histories.append(h)
    for b in MODELS[:2]:track(run/b/'primary/multitask/fold_0/best_model.pt')
    track(cohort/'checkpoint_load_audit.json')
    dataframes={'training_history':pd.concat(histories,ignore_index=True),'labels':labeldf,'patient_predictions':pd.DataFrame(rows),'confusion_matrices':pd.DataFrame(cmrows),'outcome_counts':pd.DataFrame(countrows),'fold_metrics':foldframe,'curves':pd.DataFrame(curverows),'bootstrap_intervals':cidf,'paired_comparisons':comparisons,'feature_ablations':ablation}
    for name,df in dataframes.items():df.to_csv(tables/f'{name}.csv',index=False)
    foldframe.groupby(['backbone','variant','model','task','metric']).value.agg(['count','mean','std']).reset_index().to_csv(tables/'fold_summary.csv',index=False)
    with pd.ExcelWriter(out/'plot_source_tables.xlsx',engine='openpyxl') as writer:
        for name,df in dataframes.items():df.to_excel(writer,sheet_name=name[:31],index=False)
    write_json(out/'provenance.json',dict(run=str(run),config=config,source_sha256=sources,figures=manifest,limitations=limitations,checks=dict(complete_oof_groups=len(cache),clinical_labels_verified=True,patient_ids_and_folds_verified=True,metrics_reproduced=True,confusion_orientation='x=true; y=predicted',paired_primary_intervals_recomputed=True),bootstrap=dict(seed=config['seed'],replicates=1000,confidence=.95,method='ordinary patient percentile bootstrap; paired shared resampling; AUROC/AP replicates missing an original class skipped; fitted models fixed; no multiplicity correction')))
    text='''# Completed renal study figures

All results come from the completed updated_four_task_01 experiment. No models were trained. Open **all_results.pdf** for the complete ordered figure set. Every page also has a 300-dpi PNG and a PDF with vector axes/text/curves; image and heatmap panels necessarily contain raster data.

## Figure guide

- labels_*: all four endpoint distributions overall and for each fold. Percentages include masked patients in the denominator; gray bars show masked labels.
- *_roc / *_precision_recall: primary multitask and matched single-task held-out curves. Clinical-only included separately. Subtype uses per-class OVR; binary tasks use class index 1 (high grade, present necrosis, pT3–4). ROC notes give aggregate AUROC bootstrap CI, not per-class CI. PR uses sklearn average_precision_score (non-trapezoidal average precision), with prevalence references; these are per-positive-class AP values, not macro AP.
- *_confusion_frequency: x=true, y=predicted, annotated count and percentage normalized within each true-label column. Color is frequency, not clinical risk. *_confusion_error_type: green correct/TN/TP, amber FP (or subtype class-to-class error), red FN. Subtype errors have no imposed clinical severity ordering.
- *_outcome_counts: TP/TN/FP/FN at the actual argmax decision; binary argmax is equivalent to >0.5 with ties assigned class 0. Subtype counts are one-versus-rest and overlap across panels; do not sum them as independent patients.
- *_error_rates: held-out error fraction per true class. *_training_errors: per-task training loss and validation average macro-F1 by epoch and fold, never test curves. Task loss scales can differ.
- multitask_vs_single_*: matched patient cohorts and splits; clinical-only reference. Subtype minority recall is the mean of papillary and chromophobe recall; binary recall uses the positive class.
- foldwise_*: five test-fold values and arithmetic mean ± sample SD (not confidence intervals or pooled OOF metrics). Class support and valid N are in tables/fold_metrics.csv. Undefined metrics are blank/NaN, not zero.
- bootstrap_ci_* / paired_*: verified saved percentile 95% patient-bootstrap intervals (1,000 replicates, seed 2026). Primary paired intervals were independently recomputed using identical resampled patients and verified numerically. Estimates hold fitted models fixed, omit retraining variability and are exploratory without multiplicity adjustment. AUROC/AP replicates missing a class are omitted; valid counts are exported. Other saved intervals are linked to verified OOF provenance.
- preoperative_ablations_*: mask, smoking and clinical feature ablations. POSTOPERATIVE_* is explicitly exploratory ischemia-time analysis and is not a preoperative deployment model. Both no-mask arms still use tumor-localized crops.
- *_explainability: A original windowed CT crop; B identical CT with tumor overlay; C identical CT with task-specific existing Grad-CAM. Same slice, geometry and intensity limits. Attention is not a diagnosis of hallucination, clinical validity or causal relevance. Available examples only; physician review needed.

## Data, eligibility and reproduction

The updated clinical CSV is the authoritative label source; canonical patient IDs and derived labels were checked against saved test labels. Grade excludes chromophobe and missing grades; necrosis excludes unknown labels; exclusions apply per endpoint. True and predicted patient labels, probabilities, fold assignments, matrix cells, curves and statistical comparisons are in plot_source_tables.xlsx and tables/*.csv. Masked cases remain identifiable and must not be scored.

Predictions are never pooled across experiments. Each model/variant/task has exactly one OOF test prediction per patient, using five disjoint outer test sets. Comparisons are internally evaluated research findings, not clinical decision support. No threshold was tuned on test data. CI source fingerprints and verification checks are in provenance.json.

Reproduce from project root:

```bash
python -m scripts.plot_completed_results --run outputs/updated_four_task/runs/updated_four_task_01 --out plots
```

Requires the project dependencies and openpyxl for Excel export. Existing results remain untouched; rerunning replaces this script's named plot outputs. Full script: scripts/plot_completed_results.py.

## Available-artifact limitations

'''+ '\n'.join('- '+x for x in limitations)+'\n'
    (out/'README.md').write_text(text)
    print(f'COMPLETE: {len(manifest)} figure sets; {len(cache)} verified OOF groups; workbook and source tables saved.',flush=True)

if __name__=='__main__':main()
