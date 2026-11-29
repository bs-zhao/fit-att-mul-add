"""krajbich2010 Final3 S3."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from final3_launcher import main
if __name__=="__main__":
    main(["s3","--dataset","krajbich2010",*sys.argv[1:]])
