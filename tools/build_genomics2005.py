"""Builds config/genomics2005.json: the topics of the TREC 2005 Genomics ad hoc task as conditions.

  python tools/build_genomics2005.py --obo doid.obo
The task gives every topic as a filled template (gene - disease; gene - process; two genes - function or disease; mutation - impact).
The fields below are the fields of the official topic table; the search names of the genes are common names and symbols. The topics were
read to write this file, no relevance judgment was. Subclasses and other names of the diseases come from the Disease Ontology (CC0).
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = {   # field of the topic -> search names; identifiers are the concepts that PubTator 3 gives to these names
    "Interferon-beta": ["Interferon-beta", "interferon beta", "IFN-beta", "IFNbeta", "IFNB1", "beta interferon", "interferon beta-1a", "interferon beta-1b"],
    "PRNP": ["PRNP", "prion protein", "PrP"], "IDE": ["IDE", "insulin-degrading enzyme", "insulin degrading enzyme", "insulysin"],
    "MMS2": ["MMS2", "UBE2V2"], "APC (adenomatous polyposis coli)": ["APC", "adenomatous polyposis coli"],
    "Nurr-77": ["Nurr-77", "Nur77", "Nurr77", "NR4A1", "NGFI-B", "TR3"], "Insulin receptor": ["insulin receptor", "INSR", "insulin receptors"],
    "Apolipoprotein E (ApoE)": ["apolipoprotein E", "ApoE", "APOE4", "apoE4"], "Transforming growth factor-beta1 (TGF-beta1)": ["transforming growth factor-beta1", "TGF-beta1", "TGF-beta 1", "TGFB1", "transforming growth factor-beta 1"],
    "GSTM1": ["GSTM1", "glutathione S-transferase M1", "glutathione S-transferase mu"], "nucleoside diphosphate kinase (NM23)": ["NM23", "nm23-H1", "nucleoside diphosphate kinase", "NDP kinase", "NME1", "nm23-H2"],
    "BARD1": ["BARD1"], "COP2": ["COP2", "COPII", "COP II", "Sec23", "Sec24", "Sec13"], "casein kinase II": ["casein kinase II", "casein kinase 2", "CK2", "CKII"],
    "P53": ["p53", "TP53"], "alpha7 nicotinic receptor": ["alpha7 nicotinic receptor", "alpha7 nicotinic acetylcholine receptor", "alpha 7 nicotinic acetylcholine receptor", "alpha7 nAChR", "CHRNA7", "alpha7"],
    "GABA-B receptors (GABABRs)": ["GABAB receptor", "GABA(B) receptor", "GABA-B receptor", "GABABR1", "GABABR2", "GABA(B)R1", "GABA(B)R2", "GABBR1", "GABBR2"],
    "BRCA1": ["BRCA1"], "ubiquitin": ["ubiquitin"], "L1 of HPV11": ["L1", "L1 protein", "major capsid protein L1"], "L2 of HPV11": ["L2", "L2 protein", "minor capsid protein L2"],
    "wnt": ["wnt", "Wnt-1", "wnt1"], "phospholipase A2 (PLA2)": ["phospholipase A2", "PLA2", "cPLA2"], "SAR1": ["SAR1", "Sar1p", "SAR1A"], "CFTR": ["CFTR", "cystic fibrosis transmembrane conductance regulator"],
    "Sec61": ["Sec61", "Sec61p", "SEC61A1", "Sec61beta"], "Bop": ["Bop", "Bop1"], "Pes": ["Pes", "Pes1", "pescadillo"], "Insulin-like growth factor": ["insulin-like growth factor", "insulin-like growth factor I", "IGF-I", "IGF1", "IGF-1", "IGF-II"],
    "HNF4": ["HNF4", "HNF-4", "HNF4alpha", "hepatocyte nuclear factor 4"], "COUP-TF I": ["COUP-TF I", "COUP-TFI", "COUP-TF1", "NR2F1", "COUP-TF"], "Ret": ["Ret", "c-ret"], "GDNF": ["GDNF", "glial cell line-derived neurotrophic factor"],
    "Huntingtin": ["huntingtin", "HTT", "HD gene", "IT15"], "Sonic hedgehog": ["sonic hedgehog", "Shh"], "hypocretin receptor 2": ["hypocretin receptor 2", "HCRTR2", "orexin receptor 2", "orexin-2 receptor", "OX2R", "Hcrtr2"],
    "presenilin-1": ["presenilin-1", "presenilin 1", "PS1", "PSEN1", "PS-1"], "FHM1 (familial hemiplegic migraine type 1)": ["CACNA1A", "alpha1A", "P/Q-type calcium channel", "Cav2.1"], "alpha 4-GABAA receptor": ["GABRA4", "GABAA receptor alpha4", "alpha4", "alpha 4"]}
D = {"multiple sclerosis": "multiple sclerosis", "mad cow disease": "bovine spongiform encephalopathy", "Alzheimer's disease": "Alzheimer's disease", "cancer": "cancer", "colon cancer": "colon cancer", "Parkinson's disease": "Parkinson's disease",
     "cerebral amyloid angiopathy (CAA)": "cerebral amyloid angiopathy", "breast cancer": "breast cancer", "cystic fibrosis": "cystic fibrosis", "ovarian cancer": "ovarian cancer", "Huntington's disease": "Huntington's disease", "narcolepsy": "narcolepsy", "alcoholism": "alcoholism"}
ALIAS = {"mad cow disease": ["mad cow disease", "BSE"], "cerebral amyloid angiopathy (CAA)": ["CAA"], "colon cancer": ["colon carcinoma", "colorectal cancer", "colorectal carcinoma"], "alcoholism": ["alcohol dependence", "alcohol abuse"]}
# topic: (context, context is a disease, genes, cluster of topics that share a gene)
T2 = {110: ("multiple sclerosis", "Interferon-beta", "ifnb"), 111: ("mad cow disease", "PRNP", "prnp"), 112: ("Alzheimer's disease", "IDE", "ide"), 113: ("cancer", "MMS2", "mms2"), 114: ("colon cancer", "APC (adenomatous polyposis coli)", "apc"),
      115: ("Parkinson's disease", "Nurr-77", "nur77"), 116: ("cancer", "Insulin receptor", "insr"), 117: ("Alzheimer's disease", "Apolipoprotein E (ApoE)", "apoe-a7"), 118: ("cerebral amyloid angiopathy (CAA)", "Transforming growth factor-beta1 (TGF-beta1)", "tgfb"), 119: ("breast cancer", "GSTM1", "gstm1")}
T3 = {120: ("tumor progression", "nucleoside diphosphate kinase (NM23)", "nm23"), 121: ("BRCA1 regulation", "BARD1", "brca1"), 122: ("actin assembly", "APC (adenomatous polyposis coli)", "apc"), 123: ("transport of CFTR out of the endoplasmic reticulum", "COP2", "cftr"),
      124: ("ribosome assembly", "casein kinase II", "ck2"), 125: ("preventing auto-immunity by deleting reactive T-cells before they migrate to the spleen or the lymph nodes", "Nurr-77", "nur77"), 126: ("apoptosis", "P53", "p53"),
      127: ("ethanol metabolism", "alpha7 nicotinic receptor", "apoe-a7"), 128: ("inhibitory synaptic transmission", "GABA-B receptors (GABABRs)", "gabab"), 129: ("viral entry into the host cell", "Interferon-beta", "ifnb")}
T4 = {130: ("cancer", "BRCA1", "ubiquitin", "brca1"), 131: ("the viral capsid of HPV11", "L1 of HPV11", "L2 of HPV11", "hpv"), 132: ("colon cancer", "APC (adenomatous polyposis coli)", "wnt", "apc"),
      133: ("transport from the endoplasmic reticulum (vesicle budding)", "phospholipase A2 (PLA2)", "SAR1", "sar1"), 134: ("degradation of CFTR, which leads to cystic fibrosis", "CFTR", "Sec61", "cftr"), 135: ("cell growth", "Bop", "Pes", "pes"),
      136: ("neurotoxic effects of ethanol", "alpha7 nicotinic receptor", "Apolipoprotein E (ApoE)", "apoe-a7"), 137: ("the function of the skin", "Insulin-like growth factor", "Insulin receptor", "insr"), 138: ("the function of the liver", "HNF4", "COUP-TF I", "hnf4"), 139: ("kidney development", "Ret", "GDNF", "ret")}
T5 = {140: ("ovarian cancer", "BRCA1", "brca1", "the 185delAG mutation of BRCA1"), 141: ("Huntington's disease", "Huntingtin", "htt", None), 142: ("developmental disorders", "Sonic hedgehog", "shh", None), 143: ("tracheal development", "nucleoside diphosphate kinase (NM23)", "nm23", "mutations of NM23"),
      144: ("cell growth", "Pes", "pes", None), 145: ("narcolepsy", "hypocretin receptor 2", "hcrtr2", None), 146: ("Alzheimer's disease", "presenilin-1", "psen1", None), 147: ("alcoholism", "alpha7 nicotinic receptor", "apoe-a7", None),
      148: ("neuronal calcium influx in hippocampal neurons", "FHM1 (familial hemiplegic migraine type 1)", "fhm1", "mutations of FHM1 (familial hemiplegic migraine type 1)"), 149: ("behavior", "alpha 4-GABAA receptor", "gabra4", None)}


def context(c):
    return f"The paper studies {c}" + (" or a more specific form of it." if c in D else ".")


def topics():
    out = {}
    for n, (c, g, k) in T2.items():
        out[n] = ("gene-disease", c, [g], k, [context(c), f"The paper reports results on {g}, not just a mention of it.", f"The paper gives information on the role of {g} in {c}."])
    for n, (c, g, k) in T3.items():
        out[n] = ("gene-process", c, [g], k, [context(c), f"The paper reports results on {g}, not just a mention of it.", f"The paper gives information on the role of {g} in {c}."])
    for n, (c, g, h, k) in T4.items():
        out[n] = ("gene-gene", c, [g, h], k, [context(c), f"The paper reports results on {g}, not just a mention of it.", f"The paper reports results on {h}, not just a mention of it.", f"The paper gives information on how {g} and {h} act together or on each other."])
    for n, (c, g, k, m) in T5.items():
        m = m or f"mutations of {g}"; out[n] = ("mutation", c, [g], k, [context(c), f"The paper reports results on {m}, not just a mention of it.", f"The paper gives information on the effect of {m} on {c}."])
    return {str(n): {"template": t, "context": c, "genes": g, "cluster": k, "stm": s} for n, (t, c, g, k, s) in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obo", type=Path, required=True); a = ap.parse_args(); txt = a.obo.read_text(encoding="utf-8"); N, child, par, idx = {}, {}, {}, {}
    for b in txt.split("\n[Term]\n")[1:]:
        b = b.split("\n[")[0]
        if "is_obsolete: true" in b:
            continue
        i, n = re.search(r"^id: (\S+)", b, re.M).group(1), re.search(r"^name: (.*)", b, re.M).group(1); N[i] = (n, re.findall(r'^synonym: "(.*?)" EXACT', b, re.M), re.findall(r"^xref: MESH:(\S+)", b, re.M)); par[i] = re.findall(r"^is_a: (\S+)", b, re.M)
        for p in par[i]:
            child.setdefault(p, []).append(i)
        for x in [n] + N[i][1]:
            idx.setdefault(x.lower(), set()).add(i)

    def closure(i, nxt):
        seen, todo = [], [i]
        while todo:
            for c in nxt.get(todo.pop(), []):
                if c not in seen:
                    seen.append(c); todo.append(c)
        return sorted(seen)
    ent = lambda i, extra=(): {"names": sorted({*extra, N[i][0], *N[i][1]}), "mesh": sorted(set(N[i][2])), "label": N[i][0]}; dis = {}
    for d, do in D.items():
        ids = idx.get(do.lower(), set())
        if len(ids) != 1:
            raise SystemExit(f"{d}: {ids}")
        i = next(iter(ids)); dis[d] = {"doid": i, "own": ent(i, [d, *ALIAS.get(d, [])]), "sub": {c: ent(c) for c in closure(i, child)}, "sup": {c: ent(c) for c in par[i] if N[c][0] not in ("disease", "disease of cellular proliferation")}}
    t = topics(); used = {g for v in t.values() for g in v["genes"]}
    if used != set(G):
        raise SystemExit(f"names: {used ^ set(G)}")
    out = {"source": "TREC 2005 Genomics Track ad hoc topics 110-149; Disease Ontology " + re.search(r"data-version: (\S+)", txt).group(1) + " (CC0)", "topics": t, "genes": G, "diseases": dis}
    f = ROOT / "config" / "genomics2005.json"; f.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"); print(len(t), "topics", len({v["cluster"] for v in t.values()}), "clusters", f.stat().st_size, "bytes")
    for n in ("110", "123", "130", "140", "148"):
        print(n, t[n]["stm"])
    print({d: (v["doid"], len(v["sub"])) for d, v in dis.items()})


if __name__ == "__main__":
    main()
