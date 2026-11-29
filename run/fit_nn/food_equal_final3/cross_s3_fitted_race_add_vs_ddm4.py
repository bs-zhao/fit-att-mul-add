"""food_equal: Final3 S3-fitted RACE-Add -> pretrained DDM4."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from final3_s3_fitted_cross import run
if __name__=="__main__":
    run(["--dataset","food_equal",*sys.argv[1:]])
