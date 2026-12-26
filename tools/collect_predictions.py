"""Collect the predictions of several role_classifier runs into two compact tables (one column per run).

  python tools/collect_predictions.py --runs results/<run1> results/<run2> ... [--name text]

Writes results/<ts>_role_predictions_<id>/predictions_<name>.csv (first sheet: unit, split, one label column per seed)
and predictions_extra_<name>.csv (uniform sheet), so that the predictions can be read or rescored after the GPU
session, e.g. when the reference labels of the uniform sample change after adjudication.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import new_run, save_json, table, write_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", default="learned")
    a = ap.parse_args()
    cols, base, extra = [], {}, {}
    for run in map(Path, a.runs):
        m = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
        col = f"seed{m.get('seed', run.name)}"
        cols.append(col)
        for r in table(run / "predictions.csv"):
            base.setdefault(r["unit"], {"unit": r["unit"], "split": r["split"]})[col] = r["label"]
        if (run / "predictions_extra.csv").exists():
            for r in table(run / "predictions_extra.csv"):
                extra.setdefault(r["unit"], {"unit": r["unit"], "split": r.get("split", "")})[col] = r["label"]
    stage, dest = new_run("role_predictions")
    write_table(stage / f"predictions_{a.name}.csv", ["unit", "split"] + cols, list(base.values()))
    if extra:
        write_table(stage / f"predictions_extra_{a.name}.csv", ["unit", "split"] + cols, list(extra.values()))
    save_json(stage / "runs.json", {"name": a.name, "runs": [Path(r).name for r in a.runs], "columns": cols})
    import os
    os.replace(stage, dest)
    print(f"Predictions of {len(cols)} runs ({len(base)} + {len(extra)} units) -> {dest}")


if __name__ == "__main__":
    main()
