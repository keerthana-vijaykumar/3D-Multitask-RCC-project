"""Generate optional 3D saliency for a saved task checkpoint."""
import argparse
from src.explainability import saliency
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ["arterial","segmentation","clinical","checkpoint","task"]:
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--output",default="outputs/explainability/example")
    args=parser.parse_args(); saliency(args.arterial,args.segmentation,args.clinical,args.checkpoint,args.task,args.output)
