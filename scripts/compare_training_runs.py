"""Compare saved original-CNN and frozen-UNEST OOF predictions on paired patients."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.clinical_features import TARGETS
from src.comparison import aggregate
from src.metrics import classification_metrics,bootstrap,SUMMARY
from src.utils import write_json,fingerprint

def compare_runs(main: Path,probe: Path,output: Path,samples: int=1000):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; per_class=[]; raw=[]; clinical=[]
    for variant in ['multitask','single_task']:
        for task in TARGETS:
            model='multitask' if variant=='multitask' else task
            original=aggregate(main/model,task,5)
            ids,y,probabilities,classes,signature=original
            actual=y[:,TARGETS.index(task)]
            base=classification_metrics(actual,probabilities,classes[task])
            for arm in ['microbatch_mean','fixed_mean']:
                candidate=aggregate(probe/arm/model,task,5)
                if ids!=candidate[0] or not np.array_equal(y,candidate[1]) or classes!=candidate[3] or signature['cohort_folds']!=candidate[4]['cohort_folds']:
                    raise ValueError(f'Patient/label/class/fold mismatch: {variant} {task} {arm}')
                score=classification_metrics(actual,candidate[2],classes[task])
                intervals=bootstrap(actual,probabilities,candidate[2],samples=samples,seed=2026)
                for metric in SUMMARY:
                    interval=intervals[metric]
                    rows.append({'model':variant,'task':task,'unest_arm':arm,'metric':metric,
                      'renal_main_01':base[metric],'renal_unest_frozen_01':score[metric],
                      'main_minus_unest':base[metric]-score[metric],
                      'ci_lower':interval['lower'],'ci_upper':interval['upper'],
                      'valid_bootstraps':interval['valid_replicates'],'requested_bootstraps':samples,'n':len(ids)})
                for label in classes[task]:
                    a,b=base['per_class'][label],score['per_class'][label]
                    per_class.append({'model':variant,'task':task,'unest_arm':arm,'class':label,
                      'support':a['support'],'main_recall':a['recall'],'unest_recall':b['recall'],
                      'main_precision':a['precision'],'unest_precision':b['precision'],
                      'main_f1':a['f1'],'unest_f1':b['f1']})
                if task==TARGETS[2]:
                    for name,m in [('renal_main_01',base),(f'renal_unest_frozen_01/{arm}',score)]:
                        clinical.append({'model':variant,'run':name,'sensitivity':m['sensitivity'],
                          'specificity':m['specificity'],'positive_auprc':m['positive_auprc']})
                print('Compared',variant,task,arm,flush=True)
            for name,data in [('renal_main_01',original),('unest_microbatch_mean',aggregate(probe/'microbatch_mean'/model,task,5)),('unest_fixed_mean',aggregate(probe/'fixed_mean'/model,task,5))]:
                score=classification_metrics(actual,data[2],classes[task])
                raw.append({'model':variant,'task':task,'run':name,**{metric:score[metric] for metric in SUMMARY}})
    pd.DataFrame(rows).to_csv(output/'paired_main_vs_unest.csv',index=False)
    pd.DataFrame(per_class).to_csv(output/'per_class_comparison.csv',index=False)
    pd.DataFrame(raw).to_csv(output/'performance_summary.csv',index=False)
    pd.DataFrame(clinical).drop_duplicates().to_csv(output/'necrosis_operating_points.csv',index=False)
    write_json(output/'comparison_provenance.json',{'main_root':str(main),'probe_root':str(probe),
      'main_comparison_sha256':fingerprint(main/'comparison/model_comparison.csv'),
      'probe_comparison_sha256':{a:fingerprint(probe/a/'comparison/model_comparison.csv') for a in ['microbatch_mean','fixed_mean']},
      'patients':len(ids),'bootstrap':'Paired patient-level, fixed fitted models, percentile 95% intervals; rare-class support held fixed for AUROC/AUPRC replicates.',
      'difference_direction':'renal_main_01 minus renal_unest_frozen_01',
      'limitations':['Single seed and internal validation; repeated OOF inspection makes further development exploratory.',
        'Differences include encoder architecture, frozen-vs-trained status, preprocessing, augmentation and selection rule; not an isolated test of pretraining.',
        'No multiplicity correction; intervals omit model-fitting and fold-construction variability.']})
    return pd.DataFrame(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main',type=Path,default=Path('outputs/runs/renal_main_01'))
    parser.add_argument('--probe',type=Path,default=Path('outputs/probes/renal_unest_frozen_01'))
    parser.add_argument('--output',type=Path,default=Path('outputs/comparisons/main_vs_unest'))
    parser.add_argument('--bootstrap-samples',type=int,default=1000)
    args=parser.parse_args(); compare_runs(args.main,args.probe,args.output,args.bootstrap_samples)
