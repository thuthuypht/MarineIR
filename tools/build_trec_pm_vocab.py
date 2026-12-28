"""Builds config/trec_pm_vocab.json: disease names and subclasses (Disease Ontology, CC0) and gene names for the TREC-PM topics.

  python tools/build_trec_pm_vocab.py --obo doid.obo
Only exact names/synonyms of the Disease Ontology are used. Three topic strings that DO does not list as an exact name are
mapped by hand (MANUAL). Gene aliases (GENES) were written from the topic texts before any judgment or ranking was read.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = {"non-small cell carcinoma": "lung non-small cell carcinoma", "squamous cell lung cancer": "lung squamous cell carcinoma",
          "glioma": "malignant glioma"}
TOPIC = """liposarcoma; colon cancer; meningioma; breast cancer; melanoma; lung cancer; gastrointestinal stromal tumor;
lung adenocarcinoma; gastric cancer; cholangiocarcinoma; cervical cancer; pancreatic cancer; prostate cancer; colorectal cancer;
pancreatic adenocarcinoma; pancreatic ductal adenocarcinoma; ampullary carcinoma; medullary thyroid carcinoma; neuroblastoma;
esophageal cancer; head and neck squamous cell carcinoma; leukemia; sarcoma; non-small cell carcinoma;
anaplastic large cell lymphoma; papillary thyroid carcinoma; glioblastoma; basal cell carcinoma; glioma; thyroid cancer;
adenoid cystic carcinoma; acute myeloid leukemia; non-small cell lung cancer; bladder cancer; mucosal melanoma;
inflammatory myofibroblastic tumor; squamous cell lung cancer; ovarian cancer; chondrosarcoma; endometrial cancer;
aortic aneurysm; loeys-dietz syndrome; long qt syndrome; brugada syndrome; familial hypercholesterolemia; li-fraumeni syndrome;
dilated cardiomyopathy; peutz-jeghers syndrome; malignant hyperthermia"""
GENES = {
    "CDK4": ["CDK4", "cyclin-dependent kinase 4"], "KRAS": ["KRAS", "K-RAS", "Ki-ras"], "BRAF": ["BRAF", "B-RAF", "BRAFV600E"],
    "NF2": ["NF2", "merlin", "neurofibromin 2"], "AKT1": ["AKT1", "AKT"], "FGFR1": ["FGFR1", "fibroblast growth factor receptor 1"],
    "PTEN": ["PTEN"], "CDKN2A": ["CDKN2A", "p16INK4a", "INK4a", "p16", "p14ARF"], "NRAS": ["NRAS", "N-RAS"],
    "EGFR": ["EGFR", "epidermal growth factor receptor", "HER1", "ERBB1"], "ALK": ["ALK", "anaplastic lymphoma kinase", "EML4-ALK", "NPM-ALK", "RANBP2-ALK"],
    "KIT": ["KIT", "c-KIT", "CD117"], "PIK3CA": ["PIK3CA", "PI3KCA"], "BRCA2": ["BRCA2", "BRCA1/2"], "BRCA1": ["BRCA1", "BRCA1/2"],
    "IDH1": ["IDH1", "isocitrate dehydrogenase 1", "IDH1/2", "IDH"], "STK11": ["STK11", "LKB1"], "CDK6": ["CDK6", "CDK4/6", "cyclin-dependent kinase 6"],
    "MDM2": ["MDM2", "HDM2"], "ERBB2": ["ERBB2", "HER2", "HER-2", "HER2/neu", "HER-2/neu", "neu"], "NTRK1": ["NTRK1", "TRKA", "TRK", "NTRK"],
    "MET": ["MET", "c-MET", "HGFR", "hepatocyte growth factor receptor"], "TP53": ["TP53", "p53"], "ERBB3": ["ERBB3", "HER3"], "RB1": ["RB1", "retinoblastoma protein", "pRb"],
    "NF1": ["NF1", "neurofibromin"], "PD-L1": ["PD-L1", "CD274", "B7-H1", "programmed death ligand 1"], "APC": ["APC", "adenomatous polyposis coli"],
    "LDH": ["LDH", "lactate dehydrogenase"], "RET": ["RET"], "ROS1": ["ROS1", "EZR-ROS1"], "ABL1": ["ABL1", "BCR-ABL", "BCR-ABL1", "BCR/ABL", "ABL"],
    "PTCH1": ["PTCH1", "PTCH", "patched"], "FLT3": ["FLT3", "FLT3-ITD", "FLT3/ITD"], "ATM": ["ATM"], "FGFR3": ["FGFR3", "fibroblast growth factor receptor 3"],
    "PDGFRA": ["PDGFRA", "PDGFR-alpha", "platelet-derived growth factor receptor alpha"], "MLH1": ["MLH1", "hMLH1", "microsatellite instability", "MSI"],
    "AURKA": ["AURKA", "Aurora-A", "aurora kinase A"], "PIK3R1": ["PIK3R1", "p85alpha"], "ACTA2": ["ACTA2"], "TGFBR2": ["TGFBR2"], "KCNQ1": ["KCNQ1", "KVLQT1"],
    "SCN5A": ["SCN5A"], "PCSK9": ["PCSK9"], "LMNA": ["LMNA", "lamin A/C"], "KCNH2": ["KCNH2", "HERG", "hERG"], "RYR1": ["RYR1", "ryanodine receptor"],
    "TMB": ["tumor mutational burden", "tumor mutation burden", "mutational load", "mutation load", "TMB"],
    "TIL": ["tumor infiltrating lymphocytes", "tumor infiltrating lymphocyte", "TIL", "TILs"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obo", type=Path, required=True); a = ap.parse_args()
    txt = a.obo.read_text(encoding="utf-8"); T, child, idx = {}, {}, {}
    for b in txt.split("\n[Term]\n")[1:]:
        b = b.split("\n[")[0]
        if "is_obsolete: true" in b:
            continue
        i, n = re.search(r"^id: (\S+)", b, re.M).group(1), re.search(r"^name: (.*)", b, re.M).group(1)
        T[i] = (n, re.findall(r'^synonym: "(.*?)" EXACT', b, re.M))
        for p in re.findall(r"^is_a: (\S+)", b, re.M):
            child.setdefault(p, []).append(i)
        for x in [n] + T[i][1]:
            idx.setdefault(x.lower(), set()).add(i)

    def below(i, parent, out):
        for c in child.get(i, []):
            if c not in out:
                out[c] = i; below(c, i, out)
        return out
    dis = {}
    for d in re.split(r";\s*", TOPIC.replace("\n", " ")):
        d = d.strip(); ids = idx.get(MANUAL.get(d, d), set())
        if len(ids) != 1:
            raise SystemExit(f"{d}: {ids}")
        i = next(iter(ids))
        dis[d] = {"doid": i, "label": T[i][0], "manual": d in MANUAL, "names": sorted({d, T[i][0], *T[i][1]}),
                  "below": {c: {"parent": p, "names": sorted({T[c][0], *T[c][1]})} for c, p in sorted(below(i, None, {}).items())}}
    out = {"source": "Disease Ontology " + re.search(r"data-version: (\S+)", txt).group(1) + " (CC0)", "diseases": dis, "genes": GENES}
    (ROOT / "config" / "trec_pm_vocab.json").write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")
    print(len(dis), "diseases,", sum(len(v["below"]) for v in dis.values()), "subclasses,", len(GENES), "genes")


if __name__ == "__main__":
    main()
