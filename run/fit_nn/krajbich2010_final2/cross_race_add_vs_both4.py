"""Run aRACE_g prior generation and evaluate with Final2 DDM4 AND RACE4."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final2_dual_prior_cross import evaluate
if __name__ == "__main__":
    evaluate(["--dataset", "krajbich2010", *sys.argv[1:]])
