"""Predict probabilities for a new explicitly supplied arterial CT and segmentation."""
import argparse
import json
from src.inference import infer
from src.utils import write_json

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["arterial","segmentation","clinical","checkpoint"]:
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--output")
    args=parser.parse_args()
    result=infer(args.arterial,args.segmentation,args.clinical,args.checkpoint)
    if args.output:
        write_json(args.output,result)
    print(json.dumps(result,indent=2))
