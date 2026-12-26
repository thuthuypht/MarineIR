"""One table of all role-labelling systems of a session: test units of the first sheet and the two-phase estimate.

  python tools/role_results.py [--runs results/<role_summary run> results/<role_population run> ...]

Without --runs, every role_summary and role_population run in results/ that has a learned system is used (the latest
one per system name). Writes results/<ts>_role_results_<id>/role_results.json and prints one line per system:
  RESULT <name> | test F1 mean±sd P R | minus rules [95% CI] | population F1 mean±sd P R | minus rules [CI] p(<=0)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import RESULTS, new_run, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs] if a.runs else sorted(
        list(Path(RESULTS).glob("*_role_summary_*")) + list(Path(RESULTS).glob("*_role_population_*")))
    systems, rules = {}, {}
    for run in runs:
        for fname, kind in (("role_summary.json", "test"), ("role_population.json", "population")):
            f = run / fname
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            if kind == "test":
                rules["test"] = {k: d["rules"].get(d.get("learned", {}).get("split", "test"), {}).get(k) for k in ("precision", "recall", "f1")}
            else:
                rules["population"] = {k: d["rules"].get(k) for k in ("precision", "recall", "f1", "f1_ci95")}
            L = d.get("learned")
            if not L:
                continue
            diff = L.get("minus_rules") or L.get("minus_rules_f1") or {}
            systems.setdefault(L["name"], {})[kind] = {
                "f1_mean": L["f1_mean"], "f1_sd": L["f1_sd"], "precision_mean": L["precision_mean"],
                "recall_mean": L["recall_mean"], "seeds": len(L["per_seed"]),
                "minus_rules_ci95": diff.get("ci95"), "p_le_0": diff.get("p_le_0"),
                "minus_rules_mean": diff.get("mean"), "run": run.name}
    stage, dest = new_run("role_results")
    save_json(stage / "role_results.json", {"rules": rules, "systems": systems})
    import os
    os.replace(stage, dest)
    f = lambda x: "-" if x is None else f"{x:.3f}"
    ci = lambda v: "[-]" if not v else f"[{v[0]:+.3f},{v[1]:+.3f}]"
    for k, v in rules.items():
        print(f"RULES {k} | P {f(v.get('precision'))} R {f(v.get('recall'))} F1 {f(v.get('f1'))}")
    for name, v in systems.items():
        t, p = v.get("test", {}), v.get("population", {})
        print(f"RESULT {name} | test F1 {f(t.get('f1_mean'))}±{f(t.get('f1_sd'))} P {f(t.get('precision_mean'))} "
              f"R {f(t.get('recall_mean'))} d {ci(t.get('minus_rules_ci95'))} p {t.get('p_le_0')} | pop F1 "
              f"{f(p.get('f1_mean'))}±{f(p.get('f1_sd'))} P {f(p.get('precision_mean'))} R {f(p.get('recall_mean'))} "
              f"d {ci(p.get('minus_rules_ci95'))} p {p.get('p_le_0')}")
    print("Role results:", dest)


if __name__ == "__main__":
    main()
