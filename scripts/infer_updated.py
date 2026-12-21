"""Predict four outcomes with updated ResNet18, frozen UNEST or clinical checkpoints."""
import argparse,json
from src.updated_explain import infer_updated
from src.utils import write_json
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','arterial','segmentation','clinical']:p.add_argument('--'+name,required=True)
    p.add_argument('--known-subtype',choices=['clear_cell_rcc','papillary','chromophobe']);p.add_argument('--output');a=p.parse_args()
    result=infer_updated(a.checkpoint,a.arterial,a.segmentation,a.clinical,a.known_subtype)
    if a.output:write_json(a.output,result)
    print(json.dumps(result,indent=2))
