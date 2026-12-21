"""Observed-only four-task evaluation, paired ablations and evolving research report."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from .updated_data import TASKS,CLASSES
from .updated_train import task_metrics
from .metrics import bootstrap,SUMMARY
from .evaluator import figures
from .utils import write_json

def aggregate_updated(root: Path,records,folds: int):
    files=sorted(root.glob('fold_*/test/predictions.json'))
    if len(files)!=folds or any(not (p.parent.parent/'completion.json').exists() for p in files):return None
    ids=[];labels=[];probabilities={};tasks=None
    for file in files:
        data=json.loads(file.read_text());split=pd.read_csv(file.parent.parent/'splits.csv')
        expected=set(split.loc[split.partition=='test','patient_id'])
        if set(data['patient_ids'])!=expected:raise ValueError(f'OOF prediction/split mismatch: {file}')
        if data['classes']!=CLASSES or data['tasks']!=TASKS:raise ValueError('OOF class/task schema mismatch')
        if tasks is not None and set(data['probabilities'])!=tasks:raise ValueError('Fold task sets differ')
        tasks=set(data['probabilities']);ids.extend(data['patient_ids']);labels.extend(data['labels'])
        for t,p in data['probabilities'].items():probabilities.setdefault(t,[]).extend(p)
    if len(ids)!=len(set(ids)) or set(ids)!=set(records.patient_id):raise ValueError('Missing/repeated OOF patients')
    order=np.argsort(ids);ids=np.array(ids)[order].tolist();labels=np.array(labels)[order]
    expected=records.set_index('patient_id').loc[ids,TASKS].to_numpy(int)
    if not np.array_equal(labels,expected):raise ValueError('Updated labels and OOF labels differ')
    return ids,labels,{t:np.array(p)[order] for t,p in probabilities.items()}

def compare_oof(a,b,task,samples,seed):
    if a[0]!=b[0] or not np.array_equal(a[1],b[1]):raise ValueError('Paired cohorts differ')
    valid=a[1][:,TASKS.index(task)]>=0;y=a[1][valid,TASKS.index(task)]
    ma=task_metrics(a[1],{task:a[2][task]})[task];mb=task_metrics(b[1],{task:b[2][task]})[task]
    ci=bootstrap(y,a[2][task][valid],b[2][task][valid],samples=samples,seed=seed) if samples else {}
    return [{'task':task,'metric':metric,'first':ma[metric],'second':mb[metric],
             'difference':ma[metric]-mb[metric] if ma[metric] is not None and mb[metric] is not None else None,
             'ci_lower':ci.get(metric,{}).get('lower'),'ci_upper':ci.get(metric,{}).get('upper'),
             'valid_bootstraps':ci.get(metric,{}).get('valid_replicates'),'valid_n':int(valid.sum())} for metric in SUMMARY]

def blank_missing(frame):
    """Missing cells become '' (as fillna('') did) without filling a float column with a string."""
    return frame.astype(object).where(frame.notna(),'')

def markdown_table(frame,columns=None):
    if frame.empty:return 'Not yet available.'
    frame=frame[columns] if columns else frame
    def cell(x):
        if isinstance(x,float):return '' if np.isnan(x) else f'{x:.4f}'
        return str(x).replace('|','/')
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','|'+'---|'*len(frame.columns),
                     *['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]])

def improved_section(improved_dir=None) -> list:
    """Section G blocks; imported lazily so the original report has no new import-time dependencies."""
    if improved_dir is None:
        config_path=Path('configs/improved.yaml')
        improved_dir=json.loads(config_path.read_text())['output_dir'] if config_path.exists() else 'outputs/improved_01'
    try:
        from .improved_run import report_section
        return report_section(improved_dir)
    except Exception as exc:  # never let the optional section break the original report
        return ['## G. Improved stage (per-task models; old vs new)',f'Improved section unavailable: {type(exc).__name__}: {exc}']

def improved_verdict(improved_dir=None) -> list:
    """Final-verdict blocks for the top of the report; never breaks the original report."""
    if improved_dir is None:
        config_path=Path('configs/improved.yaml')
        improved_dir=json.loads(config_path.read_text())['output_dir'] if config_path.exists() else 'outputs/improved_01'
    try:
        from .improved_run import verdict_section
        return verdict_section(improved_dir)
    except Exception as exc:
        return ['## Final verdict: original vs improved',f'No verdict yet: verdict unavailable ({type(exc).__name__}: {exc}).']

def generate_updated_report(config,run: Path,bootstrap=False,improved_dir=None):
    """Write the research report; section G shows the improved stage from improved_dir (default: configs/improved.yaml)."""
    out=Path(config['output_dir']);summary=json.loads((out/'dataset_summary.json').read_text())
    records=pd.read_csv(out/'dataset_manifest.csv');k=config['training']['folds']
    cache={};rows=[];per_class_rows=[];fold_rows=[];samples=config['training']['bootstrap_samples'] if bootstrap else 0
    for completion in sorted(run.glob('*/*/*/fold_*/completion.json')):
        done=json.loads(completion.read_text())
        for task,metric_values in json.loads((completion.parent/'test/metrics.json').read_text()).items():
            for metric in SUMMARY:
                fold_rows.append({'backbone':done['backbone'],'variant':done['variant'],
                    'model':'multitask' if len(done['tasks'])>1 else done['tasks'][0],'fold':done['fold'],
                    'task':task,'metric':metric,'value':metric_values.get(metric),'valid_n':metric_values['valid_n']})
    fold_frame=pd.DataFrame(fold_rows,columns=['backbone','variant','model','fold','task','metric','value','valid_n'])
    fold_frame.to_csv(run/'fold_metrics.csv',index=False)
    if len(fold_frame):
        fold_frame.groupby(['backbone','variant','model','task','metric']).value.agg(['count','mean','std']).reset_index().to_csv(run/'cv_summary.csv',index=False)
    source_columns=pd.read_csv(config['clinical_path'],nrows=0).columns
    pd.DataFrame([{'column':c,'cohort_n':len(records),'missing_n':int(records[c].isna().sum()),
        'nonmissing_n':int(records[c].notna().sum())} for c in source_columns]).to_csv(out/'clinical_feature_availability.csv',index=False)
    for backbone in ['unest_frozen','resnet18','clinical_only']:
        for variant in config['variants']:
            for name in ['multitask',*TASKS]:
                key=(backbone,variant,name);a=aggregate_updated(run/backbone/variant/name,records,k)
                if a is None:continue
                cache[key]=a;metrics=task_metrics(a[1],a[2]);directory=run/'evaluation'/backbone/variant/name;directory.mkdir(parents=True,exist_ok=True)
                signature=hashlib.sha256(json.dumps({'ids':a[0],'labels':a[1].tolist(),'p':{t:p.tolist() for t,p in a[2].items()}},sort_keys=True).encode()).hexdigest()
                saved=json.loads((directory/'metrics.json').read_text()) if (directory/'metrics.json').exists() else None
                meta=json.loads((directory/'provenance.json').read_text()) if (directory/'provenance.json').exists() else {}
                for task,p in a[2].items():
                    valid=a[1][:,TASKS.index(task)]>=0
                    if saved and meta.get('prediction_sha256')==signature and 'confidence_intervals' in saved[task]:
                        metrics[task]['confidence_intervals']=saved[task]['confidence_intervals']
                    elif bootstrap:
                        metrics[task]['confidence_intervals']=__import__('src.metrics',fromlist=['bootstrap']).bootstrap(
                           a[1][valid,TASKS.index(task)],p[valid],samples=samples,seed=config['seed'])
                    if not (directory/task/'curves.png').exists():figures(a[1][valid,TASKS.index(task)],p[valid],CLASSES[task],directory/task)
                    for metric in SUMMARY+['positive_auprc','sensitivity','specificity']:
                        if metric in metrics[task]:rows.append({'backbone':backbone,'variant':variant,'model':name,'task':task,
                            'metric':metric,'value':metrics[task][metric],'valid_n':int(valid.sum()),'masked_n':int((~valid).sum())})
                    for class_name,values in metrics[task]['per_class'].items():
                        per_class_rows.append({'backbone':backbone,'variant':variant,'model':name,'task':task,'class':class_name,**values})
                write_json(directory/'metrics.json',metrics)
                write_json(directory/'provenance.json',{'prediction_sha256':signature})
                write_json(directory/'predictions.json',{'patient_ids':a[0],'labels':a[1].tolist(),'probabilities':{t:p.tolist() for t,p in a[2].items()},'classes':CLASSES,'tasks':TASKS})
    evaluations=pd.DataFrame(rows,columns=['backbone','variant','model','task','metric','value','valid_n','masked_n'])
    evaluations.to_csv(run/'performance_summary.csv',index=False)
    pd.DataFrame(per_class_rows).to_csv(run/'per_class_metrics.csv',index=False)
    comparisons=[];ablations=[]
    for backbone in config['models']:
        joint=cache.get((backbone,'primary','multitask'))
        if joint is None:continue
        for task in TASKS:
            single=cache.get((backbone,'primary',task))
            if single:
                comparisons.extend([dict(backbone=backbone,comparison='multitask_minus_single',**r) for r in compare_oof(joint,single,task,samples,config['seed'])])
        for variant in config['variants']:
            other=cache.get((backbone,variant,'multitask'))
            if variant=='primary' or other is None:continue
            first,second=(other,joint) if variant=='postoperative_ischemia' else (joint,other)
            for task in TASKS:
                ablations.extend([dict(backbone=backbone,comparison=('postoperative_minus_preoperative' if variant=='postoperative_ischemia' else 'primary_minus_'+variant),**r)
                                  for r in compare_oof(first,second,task,samples,config['seed'])])
    a=cache.get(('resnet18','primary','multitask'));b=cache.get(('unest_frozen','primary','multitask'))
    if a and b:
        for task in TASKS:comparisons.extend([dict(backbone='between_backbones',comparison='resnet18_minus_unest_frozen',**r) for r in compare_oof(a,b,task,samples,config['seed'])])
    for filename,values in [('model_comparison.csv',comparisons),('feature_ablation_comparison.csv',ablations)]:
        path=run/filename;frame=pd.DataFrame(values)
        # Keep final confidence intervals when a later status-only report refreshes the file.
        if path.exists() and path.stat().st_size>2 and not bootstrap:
            previous=pd.read_csv(path)
            if len(previous)==len(frame) and len(frame) and previous.get('ci_lower',pd.Series(dtype=float)).notna().any():continue
        frame.to_csv(path,index=False)
    historical=[]
    for label,location,kind in [('original_cnn',Path('outputs/runs/renal_main_01/comparison/model_comparison.csv'),'multitask'),
                 ('original_frozen_unest',Path('outputs/probes/renal_unest_frozen_01/microbatch_mean/comparison/model_comparison.csv'),'multitask')]:
        if not location.exists():continue
        old=pd.read_csv(location)
        for backbone in config['models']:
            for task,old_task in [('subtype','tumor_histologic_subtype'),('necrosis','tumor_necrosis'),('stage','pathology_t_stage')]:
                for metric in ['auroc','macro_f1','balanced_accuracy']:
                    updated=evaluations.loc[(evaluations.backbone==backbone)&evaluations.variant.eq('primary')&evaluations.model.eq('multitask')&evaluations.task.eq(task)&evaluations.metric.eq(metric)]
                    prior=old.loc[old.task.eq(old_task)&old.metric.eq(metric)]
                    if len(updated) and len(prior):
                        x=float(updated.value.iloc[0]);y=float(prior[kind].iloc[0])
                        historical.append({'historical_run':label,'updated_backbone':backbone,'task':task,'metric':metric,'previous_value':y,'updated_value':x,
                          'descriptive_absolute_difference':x-y,'comparable_estimand':False,
                          'limitation':'Different cohort/folds and feature/model design; subtype changed 8 to 3 classes, T-stage changed categorical to binary. No causal attribution or superiority inference.'})
    pd.DataFrame(historical).to_csv(run/'historical_descriptive_comparison.csv',index=False)
    completed=len(list(run.glob('*/*/*/fold_*/completion.json')))
    plan=json.loads((run/'experiment_plan.json').read_text()) if (run/'experiment_plan.json').exists() else {'planned_fold_runs':95}
    source_counts=pd.DataFrame([dict(task=t,**{'valid':v['valid'],'masked':v['masked']},**v['classes']) for t,v in summary['final_label_counts'].items()]).pipe(blank_missing)
    primary=evaluations.loc[evaluations.variant.eq('primary')&evaluations.model.eq('multitask')&evaluations.metric.isin(['auroc','macro_f1','balanced_accuracy','positive_auprc'])]
    result_table=primary.pivot_table(index=['task','metric','valid_n'],columns='backbone',values='value').reset_index() if len(primary) else pd.DataFrame()
    best=[]
    for task in TASKS:
        candidates=primary.loc[primary.task.eq(task)&primary.metric.eq('macro_f1')]
        if len(candidates):
            top=candidates.sort_values('value',ascending=False).iloc[0]
            best.append({'task':task,'largest_observed_macro_f1_backbone':top.backbone,'macro_f1':top.value,
                         'interpretation':'Descriptive point estimate; paired uncertainty and external validation required.'})
    write_json(run/'endpoint_recommendations.json',best)
    ablationpath=run/'feature_ablation_comparison.csv'
    ablationtable=pd.read_csv(ablationpath) if ablationpath.exists() and ablationpath.stat().st_size>2 else pd.DataFrame()
    comparisonpath=run/'model_comparison.csv'
    comparisontable=pd.read_csv(comparisonpath) if comparisonpath.exists() and comparisonpath.stat().st_size>2 else pd.DataFrame()
    if len(ablationtable):ablationtable=ablationtable.loc[ablationtable.metric.isin(['macro_f1','balanced_accuracy','auroc'])]
    if len(comparisontable):comparisontable=comparisontable.loc[comparisontable.metric.isin(['macro_f1','balanced_accuracy','auroc'])]
    lines=['# Updated four-task renal tumor study',*improved_verdict(improved_dir),
      f'Status: {completed}/{plan["planned_fold_runs"]} planned fold fits completed. Tables include only complete five-fold OOF groups. Unrun or incomplete experiments are not performance evidence.',
      '## A. Dataset and clinical definitions',f'Starting clinical N={summary["starting_patients"]}; selected three-subtype N={summary["subtype_selected_patients"]}; final imaging-QC-passed N={summary["modeling_patients"]}; excluded N={summary["excluded_patients"]}.',
      markdown_table(source_counts),
      'Grade 1–2 is low; grade 3–4 is high. WHO/ISUP grade is masked for chromophobe RCC and is not an input feature. Benign T-stage code 0 is separate from malignant stage and excluded by the three-subtype eligibility rule. Missing necrosis is never automatically negative. Five selected malignant cases have source-confirmed missing necrosis, despite the initial clinician statement that all missing values were benign.',
      'Source verification: [original KiTS metadata](https://github.com/neheller/kits19/blob/master/data/kits.json); [EAU grading guidance](https://uroweb.org/guidelines/renal-cell-carcinoma/chapter/epidemiology-aetiology-and-pathology). The attached updated CSV remains the primary metadata/label source. Ischemia time is intraoperative, excluded from every preoperative arm and explicitly labeled postoperative wherever analyzed.',
      'T-stage is grouped as pT1–pT2 versus pT3–pT4. Full original distributions and missingness are in dataset_summary.json. Clinical audit, source discrepancies, label applicability, QC/background handling and patient exclusions are saved alongside the cohort manifest.',
      '## B. Models, validation and comparison',
      'ResNet18 uses a shared 3D [2,2,2,2] residual encoder with group normalization and four task heads. Frozen UNEST uses a strictly verified external renal encoder, CT plus tumor-mask regional guidance, and trainable clinical fusion/heads. Capacity and encoder optimization roles differ; the same patient folds, physical input preprocessing, deterministic augmentation bank, maximum epochs, optimizer family, clinical features, class-weight rule and validation-selection procedure are used. This is not an isolated architecture or pretraining effect.',
      'Outer fold f is tested once; the next fold validates; the remaining three train. All imputation, encoding/scaling and class weights fit training patients only. Targets are masked per task. Grade performance is conditional on an applicable observed label, not all histologies. Mild square-root inverse-frequency weights and fixed per-window valid-patient normalization are the default; focal loss and task weights are configurable, not claimed tuned unless an actual separate run exists.',
      markdown_table(result_table), '### Joint versus separate-task and backbone comparisons',markdown_table(comparisontable),
      'Confusion matrices, ROC/PR/calibration curves, task-valid counts, OOF probabilities and confidence intervals are under evaluation/. Fold training curves and checkpoints are under each model/variant/task directory.',
      '## C. Previous versus updated results',
      markdown_table(pd.DataFrame(historical)),
      'Absolute differences above are descriptive and cannot be attributed separately to labels, cohort restriction, smoking, architecture or shared learning. They compare different prediction problems and different folds; grade is a new endpoint. No percentage-point increase alone establishes clinical or scientific superiority.',
      '## D. Feature contribution and explainability',markdown_table(ablationtable),
      'Primary minus no_smoking evaluates preoperative smoking information. Primary minus imaging_only evaluates clinical information. Clinical-only provides a reference for imaging value. Primary minus no_mask tests explicit mask-channel/regional-pooling guidance; both arms retain segmentation-defined localization, so it does not test a fully segmentation-free workflow. Postoperative minus preoperative is an exploratory ischemia-time association and must not be interpreted as a deployable preoperative improvement or causal feature effect.',
      'Multitask versus equivalent task-only models addresses shared representations. Grad-CAM is saved for an outer-test example from each primary joint model under explainability/ when successfully computed; any failures are logged explicitly. Maps require physician review and do not establish causal or clinical relevance. Statistical ablations, not attention alone, support feature-contribution claims.',
      '## E. Clinical interpretation and limitations',
      'This is a feasibility study for preoperative renal tumor characterization in a selected three-RCC-subtype cohort, not the full population of renal masses. Small sample size, class imbalance, masked grade/necrosis, acquisition heterogeneity and possible pretraining-source overlap limit interpretation. Bootstrap resamples patients with fitted models fixed, omits training variability, and endpoints/ablations are exploratory without multiplicity correction. Repeated inspection of this cohort makes additional development exploratory; external/untouched validation is required.',
      'Predictions do not establish a basis for choosing partial versus radical nephrectomy. Surgical decisions depend on anatomy, renal function, comorbidity and other factors not validated as a decision endpoint here. Future decision-support research requires external calibration, prespecified clinical utility analyses, physician review and prospective evaluation.',
      '## F. Recommendations',markdown_table(pd.DataFrame(best)),
      'Best point estimates above are provisional descriptions, not a universal winning model. Judge paired intervals, minority-class recall, calibration and clinical operating points. Shared learning is justified only if its controlled comparisons show reproducible endpoint benefit without unacceptable harm elsewhere. Next steps: independently confirm labels and applicability, validate externally, repeat prespecified seeds for finalists, and use inner validation for any focal-loss/task-weight/regularization or partial-fine-tuning search. Do not tune from these outer predictions.',
      *improved_section(improved_dir),
      '## Reproduction',
      'Run from the repository root: python -m scripts.prepare_updated; python -m scripts.train_updated. To continue an interrupted suite: python -m scripts.train_updated --resume. See README_UPDATED.md for complete VS Code commands, output roles and inference/explanation instructions. Existing historical runs are retained.']
    (run/'research_report.md').write_text('\n\n'.join(lines)+'\n')
    write_json(run/'report_status.json',{'completed_fold_runs':completed,'planned_fold_runs':plan['planned_fold_runs'],'complete_oof_groups':len(cache),
      'metrics_are_observed_only':True,'bootstrap_computed_this_refresh':bool(bootstrap)})
