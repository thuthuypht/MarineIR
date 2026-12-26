"""Generate evidence/roles.tex (macros and table rows) for the expert evaluation of role extraction.

  python evidence/roles_from_json.py          (run from the repository root; reads annotations/roles/ and roles_uniform/)

Inputs: role_annotation_gold.csv, gold_status.json, agreement.json, assignment.json, role_sampling.json and
role_articles.tsv in annotations/roles/, written by tools/role_sheets.py (merge, finalize), tools/role_sampling.py
and the article strata of the census corpus. Rerun after adjudication: every number in the section follows.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ANN = REPO / "annotations" / "roles"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
from common import table  # noqa: E402
from roles import prf  # noqa: E402
import role_summary as rsum  # noqa: E402


def f2(x):
    return f"{x:.2f}" if x is not None else "--"


def pct(x):
    return f"{100 * x:.1f}"


def main():
    gold_rows = [r for r in table(ANN / "role_annotation_gold.csv") if (r.get("gold_label") or "").strip()]
    sheet_all = table(ANN / "role_annotation_gold.csv")
    status = json.loads((ANN / "gold_status.json").read_text())
    agree = json.loads((ANN / "agreement.json").read_text())
    plan = json.loads((ANN / "assignment.json").read_text())
    frame = json.loads((ANN / "role_sampling.json").read_text())
    strata = {r["doc"]: r["stratum"] for r in csv.DictReader(open(ANN / "role_articles.tsv"), delimiter="\t")}
    units_of = lambda docs: sum(r["doc"] in set(docs) for r in sheet_all)

    def micro(rows):
        return rsum.prf(*rsum.counts([r["gold_label"] for r in rows], [r["rule_label"] for r in rows]))

    m_all = micro(gold_rows)
    test = [r for r in gold_rows if r["split"] == "test"]
    m_test = micro(test)
    gold = {r["unit"]: r["gold_label"] for r in gold_rows}
    rules = {r["unit"]: r["rule_label"] for r in gold_rows}
    ci_all = rsum.bootstrap(rsum.by_article([r["unit"] for r in gold_rows], gold, {"rules": rules}), {"rules": rules}, 10000)["rules"]
    ci_test = rsum.bootstrap(rsum.by_article([r["unit"] for r in test], gold, {"rules": rules}), {"rules": rules}, 10000)["rules"]
    w = rsum.weighted_rules(gold_rows, frame, 10000)
    from collections import Counter
    err = Counter((r["gold_label"], r["rule_label"]) for r in gold_rows if r["gold_label"] != r["rule_label"])
    missed = sum(c for (g, p), c in err.items() if p == "none")
    spurious = sum(c for (g, p), c in err.items() if g == "none")
    wrong = sum(c for (g, p), c in err.items() if g != "none" and p != "none")
    links = [(r.get("link_correct") or "").lower() for r in gold_rows if r.get("rule_source", "").startswith("linked")
             and r["rule_label"] != "none"]
    lc, lw, lu = links.count("yes"), links.count("no"), links.count("unknown")
    aqua = [r for r in gold_rows if strata[r["doc"]] in ("salmon", "shrimp")]
    capt = [r for r in gold_rows if strata[r["doc"]] in ("tuna", "capture")]
    m_aq, m_cf = micro(aqua), micro(capt)
    role_g = [r["gold_label"].split(":")[-1] for r in gold_rows]
    role_p = [r["rule_label"].split(":")[-1] for r in gold_rows]
    order = ["taxon", "system", "gear", "observed_at", "reared_at", "fished_in", "landed_at", "origin", "destination", "target_taxon"]
    by_role = prf(role_g, role_p, order)
    names = {"taxon": "taxon", "system": "holding system", "gear": "gear", "observed_at": "observed at",
             "reared_at": "reared at", "fished_in": "fished in", "landed_at": "landed at", "origin": "origin",
             "destination": "destination", "target_taxon": "target taxon"}
    rows_tex = []
    for k in order:
        v = by_role[k]
        if not (v["support"] or v["predicted"]):
            continue
        rows_tex.append(f"\\role{{{names[k]}}} & {v['support']} & {v['predicted']} & {f2(v['precision'] if v['predicted'] else None)} & "
                        f"{f2(v['recall'] if v['support'] else None)}\\\\")
    bt = agree["by_mention_type"]
    a_info, b_info = set(plan["A"]), set(plan["B"])
    role_recall = {"roleRtaxon": f2(by_role["taxon"]["recall"]), "roleRholding": f2(by_role["system"]["recall"]),
                   "roleRgear": f2(by_role["gear"]["recall"]), "rolePtaxon": f2(by_role["taxon"]["precision"])}
    mac = {**role_recall,
        "roleN": len(sheet_all), "roleArticles": len({r["doc"] for r in sheet_all}),
        "rolePerStratum": min(Counter(strata.values()).values()),
        "roleSentences": frame["sampled_sentences"],
        "roleAunits": units_of(a_info), "roleAarticles": len(a_info), "roleBunits": units_of(b_info), "roleBarticles": len(b_info),
        "roleOverlapArticles": len(plan["both"]), "roleOverlapUnits": agree["overlap_units"],
        "roleAgree": pct(agree["agreement"]), "roleKappa": f2(agree["kappa_label"]), "roleKappaRole": f2(agree["kappa_role_only"]),
        "roleKappaTaxon": f2(bt["taxon"]["kappa"]), "roleNTaxon": bt["taxon"]["units"],
        "roleKappaPlace": f2(bt["place"]["kappa"]), "roleNPlace": bt["place"]["units"],
        "roleKappaSystem": f2(bt["system"]["kappa"]), "roleNSystem": bt["system"]["units"],
        "roleKappaGear": f2(bt["gear"]["kappa"]), "roleNGear": bt["gear"]["units"],
        "roleRefBoth": agree["referent_agreement"]["both_filled"], "roleRefAgree": agree["referent_agreement"]["agree"],
        "roleDis": agree["disagreements"]["units"], "roleDisLabel": agree["disagreements"]["label"],
        "roleDisRef": agree["disagreements"]["referent"], "roleDisNeg": agree["disagreements"]["negated"],
        "rolePending": status["pending_adjudication"], "roleLabelled": status["labelled"],
        "roleGoldRoles": sum(r["gold_label"] != "none" for r in gold_rows),
        "roleP": f2(m_all["precision"]), "roleR": f2(m_all["recall"]), "roleF": f2(m_all["f1"]),
        "roleFlo": f2(ci_all[0]), "roleFhi": f2(ci_all[1]),
        "roleTestUnits": len(test), "roleTrainUnits": sum(r["split"] == "train" for r in gold_rows), "roleDevUnits": sum(r["split"] == "dev" for r in gold_rows), "roleTestArticles": len({r["doc"] for r in test}),
        "roleTestP": f2(m_test["precision"]), "roleTestR": f2(m_test["recall"]), "roleTestF": f2(m_test["f1"]),
        "roleTestFlo": f2(ci_test[0]), "roleTestFhi": f2(ci_test[1]),
        "roleWP": f2(w["precision"]), "roleWR": f2(w["recall"]), "roleWRlo": f2(w["recall_ci95"][0]),
        "roleWRhi": f2(w["recall_ci95"][1]), "roleWF": f2(w["f1"]), "roleWFlo": f2(w["f1_ci95"][0]), "roleWFhi": f2(w["f1_ci95"][1]),
        "roleCandSent": w["candidate_sentences"], "roleCandShare": pct(w["candidate_share_with_rule_event"]),
        "roleSampleShare": pct(w["sample_share_with_rule_event"]), "roleImputed": w["articles_without_sampled_negatives"],
        "roleMissed": missed, "roleSpurious": spurious, "roleWrong": wrong,
        "roleMissedObs": err[("observation:taxon", "none")], "roleObsAsRear": err[("observation:taxon", "rearing:taxon")],
        "roleLinks": lc + lw + lu, "roleLinksAssessed": lc + lw, "roleLinksCorrect": lc, "roleLinksWrong": lw, "roleLinksUnknown": lu,
        "roleLinkPct": pct(lc / (lc + lw)) if lc + lw else "--",
        "roleAquaP": f2(m_aq["precision"]), "roleAquaR": f2(m_aq["recall"]),
        "roleCaptP": f2(m_cf["precision"]), "roleCaptR": f2(m_cf["recall"]),
    }
    uni = sorted((REPO / "results").glob("*_role_sheet_uniform_*/role_sheet.json"))
    if uni:
        u = json.loads(uni[-1].read_text())
        mac.update({"roleUniformUnits": u["units"], "roleUniformSentences": sum(v["sampled"] for v in u["articles"].values()),
                    "roleUniformArticles": sum(v["sampled"] > 0 for v in u["articles"].values())})
    UA = REPO / "annotations" / "roles_uniform"
    if (UA / "agreement.json").exists():
        ua = json.loads((UA / "agreement.json").read_text())
        us = json.loads((UA / "gold_status.json").read_text())
        ub = ua["by_mention_type"]
        ug = [r for r in table(UA / "role_annotation_gold.csv") if (r.get("gold_label") or "").strip()]
        ru = (lambda j: j.get("final", j["agreed"]))(json.loads((UA / "rules_on_uniform.json").read_text())) if (UA / "rules_on_uniform.json").exists() else {}
        mac.update({
            "roleUOverlap": ua["overlap_units"], "roleUAgree": pct(ua["agreement"]), "roleUKappa": f2(ua["kappa_label"]),
            "roleUKappaRole": f2(ua["kappa_role_only"]), "roleUKappaTaxon": f2(ub["taxon"]["kappa"]), "roleUNTaxon": ub["taxon"]["units"],
            "roleUKappaPlace": f2(ub["place"]["kappa"]), "roleUNPlace": ub["place"]["units"],
            "roleUDis": ua["disagreements"]["units"], "roleUPending": us["pending_adjudication"], "roleULabelled": us["labelled"],
            "roleURefBoth": ua["referent_agreement"]["both_filled"], "roleURefAgree": ua["referent_agreement"]["agree"],
            "roleUGoldRoles": sum(r["gold_label"] != "none" for r in ug), "roleUNone": sum(r["gold_label"] == "none" for r in ug),
            "roleURulePred": ru.get("predicted", "--"), "roleURuleTP": ru.get("tp", "--"), "roleURuleR": f2(ru.get("recall")),
        })
    pops = [p for p in sorted((REPO / "results").glob("*_role_population_*/role_population.json"))]
    if pops:
        pop = json.loads(pops[-1].read_text())
        rp = pop["rules"]
        mac.update({
            "rolePopArticles": pop["articles"], "rolePopCand": pop["candidate_sentences_estimated"],
            "rolePopRoles": f"{pop['weighted_reference_roles']:.0f}", "rolePopBase": pop["base_units"], "rolePopUniform": pop["uniform_units"],
            "rolePopP": f2(rp["precision"]), "rolePopPlo": f2(rp["precision_ci95"][0]), "rolePopPhi": f2(rp["precision_ci95"][1]),
            "rolePopR": f2(rp["recall"]), "rolePopRlo": f2(rp["recall_ci95"][0]), "rolePopRhi": f2(rp["recall_ci95"][1]),
            "rolePopF": f2(rp["f1"]), "rolePopFlo": f2(rp["f1_ci95"][0]), "rolePopFhi": f2(rp["f1_ci95"][1]),
        })
    # Learned classifiers (Kaggle runs), transcribed from role_results.json into annotations/roles/kaggle_learned_results.json
    lr_path = ANN / "kaggle_learned_results.json"
    learned_rows = []
    if lr_path.exists():
        L = json.loads(lr_path.read_text())
        pm = lambda d: f"{d['f1_mean']:.2f}\\,$\\pm$\\,{d['f1_sd']:.2f}" if d.get("f1_sd") else f"{d['f1_mean']:.2f}"
        ci = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]".replace("+", "$+$").replace("-", "$-$") if v else "--"
        for s in L["systems"]:
            t, p = s.get("test", {}), s.get("population", {})
            learned_rows.append(f"{s['label']} & {pm(t) if t else '--'} & {f2(p.get('precision_mean'))} & {f2(p.get('recall_mean'))} & "
                                f"{pm(p) if p else '--'} & {ci(p.get('minus_rules_ci95'))}\\\\")
        for key, s in ((k, next(x for x in L["systems"] if x["key"] == v)) for k, v in L["named"].items()):
            t, p = s.get("test", {}), s.get("population", {})
            mac.update({f"roleL{key}Name": s["label"], f"roleL{key}TestF": f2(t.get("f1_mean")), f"roleL{key}TestSD": f2(t.get("f1_sd")),
                        f"roleL{key}TestP": f2(t.get("precision_mean")), f"roleL{key}TestR": f2(t.get("recall_mean")),
                        f"roleL{key}PopF": f2(p.get("f1_mean")), f"roleL{key}PopSD": f2(p.get("f1_sd")),
                        f"roleL{key}PopP": f2(p.get("precision_mean")), f"roleL{key}PopR": f2(p.get("recall_mean")),
                        f"roleL{key}DLo": f2(p.get("minus_rules_ci95", [None])[0]), f"roleL{key}DHi": f2(p.get("minus_rules_ci95", [None, None])[1]),
                        f"roleL{key}Pval": f"{p['p_le_0']:.3f}" if p.get("p_le_0") is not None else "--"})
        mac.update({f"roleL{k}": v for k, v in L.get("macros", {}).items()})
    out = ["% Generated by evidence/roles_from_json.py from annotations/roles/ -- do not edit by hand."]
    for k, v in mac.items():
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out.append("\\newcommand{\\roletablerows}{" + "\n".join(rows_tex) + "}")
    out.append("\\newcommand{\\rolelearnedrows}{" + "\n".join(learned_rows) + "}")
    (HERE / "roles.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
