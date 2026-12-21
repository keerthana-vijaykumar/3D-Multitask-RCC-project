"""Predict renal pathology probabilities with a frozen-UNEST head checkpoint."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.clinical_features import NUMERIC,CATEGORICAL
from src.dicom_loader import load_pair
from src.frozen_features import load_encoder,encode
from src.frozen_probe import FrozenFusionHeads
from src.preprocessing import preprocess
from src.qc import check_pair
from src.utils import write_json

def infer_frozen(arterial: str,segmentation: str,clinical: str,checkpoint: str) -> dict:
    """Use the exact pretrained backbone, preprocessing and fold-fitted transforms."""
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state.get('model_type')!='frozen_unest_heads':
        raise ValueError('Expected a trusted frozen UNEST head checkpoint')
    config=state['config']; torch.set_num_threads(config.get('cpu_threads',2))
    ct,mask=load_pair(arterial,segmentation)
    check_pair(ct,mask,config)
    image=preprocess(ct,mask,config['preprocessing'])
    with tempfile.TemporaryDirectory() as temporary:
        encoder=load_encoder(config['bundle'],Path(temporary))
        vector=encode(encoder,torch.from_numpy(image)[None]).numpy()
    transformed=state['feature_scaler'].transform(vector)
    values=json.loads(Path(clinical).read_text())
    row=pd.DataFrame([{k:values.get(k,float('nan')) for k in NUMERIC+CATEGORICAL}])
    covariates=state['clinical_transformer'].transform(row)
    model=FrozenFusionHeads(state['feature_dim'],state['clinical_dim'],state['classes'],state['tasks'],config['training']['dropout'])
    model.load_state_dict(state['model'],strict=True);model.eval()
    with torch.no_grad():
        logits=model(torch.tensor(transformed,dtype=torch.float32),torch.tensor(covariates,dtype=torch.float32))
    return {task:{'prediction':state['classes'][task][int(output.argmax(1))],
                  'probabilities':dict(zip(state['classes'][task],output.softmax(1)[0].tolist()))}
            for task,output in logits.items()}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['arterial','segmentation','clinical','checkpoint']:
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--output');args=parser.parse_args()
    result=infer_frozen(args.arterial,args.segmentation,args.clinical,args.checkpoint)
    if args.output:
        write_json(args.output,result)
    print(json.dumps(result,indent=2))
