"""LLM judges on the assessor calibration set (two engineering-probe questions judged by both experts before the main round).

  python tools/judge_practice.py prepare [--a <C2 ChuyenGia1.xlsx> --b <C2 ChuyenGia2.xlsx>]   -> results/<ts>_practice_<id>/pairs.jsonl
  python tools/llm_judge.py --pairs results/<practice run>/pairs.jsonl --model ...
  python tools/judge_practice.py score --practice results/<practice run> --judge results/<judge run>

The calibration workbooks (annotations/practice/) hold 37 question-paper pairs with the grades of both experts; the
questions' relevance descriptions are translated in data/queries/practice_relevance_en.csv. Note: the assessment rule on
holding systems that the judges receive was written after the experts discussed three of these pairs, so this check is
not fully independent of the prompt. Prints PRACTICE lines and writes summary.json.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import lines, new_run, read_json, save_json, save_lines, table  # noqa: E402

PRACTICE = ROOT / "annotations" / "practice"


def grades(book):
    import openpyxl
    ws = openpyxl.load_workbook(book, read_only=True, data_only=True)["ChamDiem"]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    i_q, i_id, i_g = head.index("qid"), head.index("id"), head.index("diem")
    return {(r[i_q], r[i_id]): int(r[i_g]) for r in rows[1:] if r[i_id] and r[i_g] not in (None, "")}


def cmd_prepare(a):
    import judging
    ga, gb = grades(a.a), grades(a.b)
    if set(ga) != set(gb):
        raise SystemExit("the two workbooks hold different pairs")
    meta = {r["qid"]: r for r in table(ROOT / "data" / "queries" / "practice_relevance_en.csv")}
    docs = judging.corpus_index(judging.default_corpus_file(), {d for _, d in ga})
    out = []
    for (q, d) in sorted(ga):
        doc = docs[d]
        ab = (doc.get("abstract") or "").strip()
        ab = ab if len(ab) <= 1800 else ab[:1800].rsplit(" ", 1)[0] + " ..."
        ex = judging.snippets(doc, meta[q]["question"])
        out.append({"qid": q, "id": d, "query": meta[q]["question"], "narrative": meta[q]["relevance_en"],
                    "title": doc.get("title", ""), "abstract": ab or "(no abstract)", "excerpts": " | ".join(ex) if ex else "(none)",
                    "expert_1": ga[(q, d)], "expert_2": gb[(q, d)]})
    stage, dest = new_run("practice")
    save_lines(stage / "pairs.jsonl", out)
    save_json(stage / "practice.json", {"pairs": len(out), "workbooks": [Path(a.a).name, Path(a.b).name]})
    os.replace(stage, dest)
    print(f"Practice run: {dest} ({len(out)} pairs)")


def cmd_score(a):
    from judge_external import kappa
    pairs = {(p["qid"], p["id"]): p for p in lines(Path(a.practice) / "pairs.jsonl")}
    jmeta = read_json(Path(a.judge) / "judge.json")
    out = {"practice_run": Path(a.practice).name, "judge_run": Path(a.judge).name, "pairs": len(pairs), "judges": {}}
    e1 = [p["expert_1"] for p in pairs.values()]
    e2 = [p["expert_2"] for p in pairs.values()]
    out["experts"] = {"exact": round(sum(x == y for x, y in zip(e1, e2)) / len(e1), 4), "kappa_linear": kappa(e1, e2, "linear")}
    for m, info in jmeta["models"].items():
        llm = {(r["qid"], r["id"]): int(r["grade"]) for r in table(Path(a.judge) / info["file"])}
        g = [llm[k] for k in pairs]
        res = {}
        for name, ref in (("expert_1", e1), ("expert_2", e2)):
            res[name] = {"exact": round(sum(x == y for x, y in zip(ref, g)) / len(g), 4), "kappa": kappa(ref, g),
                         "kappa_linear": kappa(ref, g, "linear")}
        agreed = [(x, z) for x, y, z in zip(e1, e2, g) if x == y]
        res["agreed_pairs"] = {"n": len(agreed), "exact": round(sum(x == z for x, z in agreed) / max(1, len(agreed)), 4),
                               "kappa_linear": kappa([x for x, _ in agreed], [z for _, z in agreed], "linear")}
        res["confusion_e1_llm"] = dict(sorted(Counter(f"{x}-{y}" for x, y in zip(e1, g)).items()))
        res["llm_dist"] = dict(Counter(g))
        out["judges"][m] = res
        print(f"PRACTICE {m} | n {len(g)} | vs E1 exact {res['expert_1']['exact']:.3f} kw {res['expert_1']['kappa_linear']} | "
              f"vs E2 exact {res['expert_2']['exact']:.3f} kw {res['expert_2']['kappa_linear']} | on agreed pairs exact "
              f"{res['agreed_pairs']['exact']:.3f} (n {res['agreed_pairs']['n']}) | LLM {res['llm_dist']}")
    print(f"PRACTICE experts | exact {out['experts']['exact']:.3f} kw {out['experts']['kappa_linear']}")
    save_json(Path(a.practice) / "summary.json", out)
    save_json(Path(a.judge) / "practice_summary.json", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("prepare")
    p.add_argument("--a", default=str(PRACTICE / "C2_LuyenTap_ChamDiem_ChuyenGia1_v2.xlsx"))
    p.add_argument("--b", default=str(PRACTICE / "C2_LuyenTap_ChamDiem_ChuyenGia2_MoPhong_v2.xlsx"))
    c = s.add_parser("score"); c.add_argument("--practice", required=True); c.add_argument("--judge", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
