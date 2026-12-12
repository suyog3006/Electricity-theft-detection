"""Print the best supervised sequence run (by mean CV AP) among the given name prefixes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluate as E

prefixes = sys.argv[1:] or ["DL_A", "DL_B", "DL_G"]
R = E.load_results()
R = R[R.experiment.str.startswith(tuple(prefixes)) & R.model.isin(["cnn", "hybrid"])
      & ~R.experiment.str.contains("time_shuffled|features_only")
      # zero fill writes 0 kWh into gaps; it is reported as a contrast but never selected (D16)
      & ~R.rep.fillna("").str.replace(" ", "").str.contains('"impute":"zero"')]
print(R.sort_values("AP_mean", ascending=False).experiment.iloc[0])
