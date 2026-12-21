"""Predict four outcomes with updated ResNet18, frozen UNEST or clinical checkpoints, or with --improved models."""
import argparse,json
from src.updated_explain import infer_updated
from src.utils import write_json

def main(argv=None):
    # --improved is read first so that, without it, the arguments are exactly the original ones.
    pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--improved',nargs='?',const='DEFAULT');improved=pre.parse_known_args(argv)[0].improved
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','arterial','segmentation','clinical']:p.add_argument('--'+name,required=not (name=='checkpoint' and improved))
    p.add_argument('--known-subtype',choices=['clear_cell_rcc','papillary','chromophobe']);p.add_argument('--output')
    p.add_argument('--improved',nargs='?',const='DEFAULT',metavar='MODELS',help='Use the saved improved-stage models (default outputs/improved_01/final_models/improved_models.joblib)')
    a=p.parse_args(argv)
    if a.improved:
        from src.improved_infer import DEFAULT_MODELS,infer_improved
        result=infer_improved(DEFAULT_MODELS if a.improved=='DEFAULT' else a.improved,a.arterial,a.segmentation,a.clinical,a.known_subtype)
    else:
        result=infer_updated(a.checkpoint,a.arterial,a.segmentation,a.clinical,a.known_subtype)
    if a.output:write_json(a.output,result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
