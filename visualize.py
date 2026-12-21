"""Save a QC montage for one arterial CT/mask pair."""
import argparse
from src.dicom_loader import load_pair
from src.visualization import montage

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arterial",required=True); parser.add_argument("--segmentation",required=True)
    parser.add_argument("--output",required=True); args=parser.parse_args()
    montage(*load_pair(args.arterial,args.segmentation),args.output)
