"""Pack the code for the Kaggle dataset 'marineir-v2-code' (lean: no git history, manuscripts or caches).

  python tools/pack_kaggle.py [--out ../kaggle_upload/marineir-v2-code.zip]

The archive holds one folder INFORMATICA_MarineIR/ (the notebook installs it from /kaggle/input). It stays below the
3.8 MB limit of the browser upload used so far; the script stops if it does not.
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "cache", "drive_upload", "__pycache__", ".pytest_cache"}
# Trained-model outputs are regenerated on Kaggle and would push the archive past the upload limit.
SKIP_RUN_KINDS = ("_role_classifier_", "_role_combined_", "_role_predictions_", "_role_population_", "_role_summary_",
                  "_role_results_", "_role_scores_", "_rank_torch_", "_rank_llm_", "_judge_", "_external_", "_evaluation_", "_rank_frozen_", "_rank_merged_",
                  "_role_units_", "_events_hybrid_", "_pilot_stats_", "_role_llm_")   # large runs: from notebook output
LIMIT = 3.8e6


def keep(rel):
    parts = rel.parts
    if any(p in SKIP_DIRS for p in parts) or parts[0].startswith("manuscript_v"):
        return False
    if parts[0] == "results" and len(parts) > 1 and any(k in parts[1] for k in SKIP_RUN_KINDS):
        return False
    if parts[0] == "annotations" and len(parts) > 1 and "_rank_" in parts[1] and "_k" in parts[1]:
        return False                      # judging pools: rebuilt from the run on Kaggle
    if parts[0] == "data" and rel.name in ("documents.jsonl", "excluded.tsv") and "pmc498" in str(rel):
        return False                      # frozen corpus: a separate Kaggle dataset (marineir-corpus-498)
    return not rel.name.endswith((".pyc", ".log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "kaggle_upload" / "marineir-v2-code.zip")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and keep(p.relative_to(ROOT)))
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("INFORMATICA_MarineIR") / p.relative_to(ROOT))
    size = a.out.stat().st_size
    print(f"{a.out}  {len(files)} files  {size / 1e6:.2f} MB  version {(ROOT / 'VERSION').read_text().split()[0]}")
    if size > LIMIT:
        raise SystemExit("archive above the 3.8 MB upload limit")


if __name__ == "__main__":
    main()
