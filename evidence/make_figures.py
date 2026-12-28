"""Figures of the manuscript (vector PDF for LaTeX, 600-dpi PNG for submission systems).

  cd manuscript_v7 && python figures/make_figures.py

Numbers are read from the generated evidence macros (evidence/census.tex, probe_v2.tex, roles.tex) and from
../annotations/roles/kaggle_run4_results.json, never typed by hand. Colours: Okabe-Ito-like categorical slots validated
for colour-vision deficiency (blue #257de0, orange #f47230, aqua #00b894) and a one-hue blue ordinal ramp; all text
is near-black on white. Width 124 mm = the text width of the Informatica class.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
REPO = HERE.parent
W = 124 / 25.4                     # text width in inches
INK, INK2, GRID = "#191919", "#555555", "#d9d9d9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_D, AQUA_D = "#1757ac", "#00805f"
VIOLET = "#6a4ce2"   # categorical slot 7 of the validated palette (LLM baseline)
RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#84b9f3"]   # dark -> light (ordinal)
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 600,
})


def macros(*files):
    out = {}
    for f in files:
        t = (MS / "evidence" / f).read_text(encoding="utf-8")
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\n(?=\\newcommand|%|$)", t + "\n", re.S):
            out[m.group(1)] = m.group(2).strip().lstrip("%").strip()
    return out


def rows(block):
    """table rows of a macro like {a & b \\\\ c & d \\\\}"""
    out = []
    for line in block.split("\\\\"):
        line = line.strip().strip("%").strip()
        if line:
            out.append([c.strip() for c in line.split("&")])
    return out


def num(s):
    return float(str(s).replace(",", "").replace("$", "").strip() or "nan")


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    print("wrote", name)


def clean_axes(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ Figure 1
def box(ax, x, y, w, h, title, body="", kind="proc", tsize=7.2, bsize=6.2):
    style = {"store": ("#e8f1fc", BLUE_D), "proc": ("#ffffff", "#3a3a3a"), "know": ("#e3f6f0", AQUA_D),
             "out": ("#fff1e8", "#b4501c"), "query": ("#f2f2f2", "#3a3a3a")}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", facecolor=style[0],
                                edgecolor=style[1], linewidth=0.9, zorder=3))
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=tsize, fontweight="bold", zorder=4)
    if body:
        ax.text(x + w / 2, y + h - 2.1 - tsize * 0.62, body, ha="center", va="top", fontsize=bsize, color=INK,
                linespacing=1.25, zorder=4)


def arrow(ax, p, q, color=INK2, ls="-", lw=1.0, rad=0.0, label=None, lpos=0.5, loff=(0, 1.2), ha="center"):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, linewidth=lw, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + loff[0]
        y = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(x, y, label, fontsize=5.8, color=INK2, ha=ha, va="bottom", style="italic", zorder=5,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


def poly(ax, pts, color=INK2, ls="-", lw=1.0):
    """elbow connector ending in an arrow head"""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def figure_pipeline():
    fig = plt.figure(figsize=(W, W * 1.04))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.axis("off")
    # lanes
    for y0, y1, lab in ((72, 103, "INDEXING  ·  once per corpus"), (14.5, 52.5, "QUERY TIME  ·  for each question")):
        ax.add_patch(Rectangle((0.5, y0), 99, y1 - y0, facecolor="#f7f7f7", edgecolor="#bfbfbf", linewidth=0.6, zorder=0))
        ax.text(98.6, y1 - 1.0, lab, fontsize=6.3, fontweight="bold", color=INK2, va="top", ha="right", zorder=1)
    # indexing lane
    box(ax, 2, 75, 21, 23, "Full-text articles", "PMC Open Access, JATS\nCC BY / CC0, frozen\nchecksum; Methods and\nResults paragraphs", "store")
    box(ax, 28, 75, 28, 23, "Event extraction",
        "clause split · 6 event triggers\nnegation, hedge and background\nfilters · anaphor links (paragraph,\nsection, document scope)\n+ classifier index (M6h–M8h)", "proc")
    box(ax, 61, 75, 37, 23, "Event index  $E_d$",
        "assertion = (event $e$, role $r$, value $v$,\nsource span $p$, confidence $a$)\ntransfer · rearing · observation ·\ncapture · intended capture · landing\nsite roles never interchangeable", "store")
    arrow(ax, (23, 86.5), (28, 86.5))
    arrow(ax, (56, 86.5), (61, 86.5))
    # ontology (between the lanes), with a worked proof
    box(ax, 2, 55, 78, 14.5, "", "", "know")
    ax.text(4, 68.2, "Ontology with edge provenance", fontsize=7.2, fontweight="bold", va="top", zorder=4)
    ax.text(4, 64.4, "Taxonomy (WoRMS): 49 taxa, 38 parent edges", fontsize=6.1, va="top", zorder=4)
    ax.text(4, 61.1, "Places: 42, with 23 containment edges (FAO, Marine Regions)", fontsize=6.1, va="top", zorder=4)
    ax.text(4, 57.8, "every edge: source · retrieval date · status (verified / pending)", fontsize=6.1, va="top",
            color=INK2, zorder=4)
    ax.plot([53.5, 53.5], [56.5, 68], color=AQUA_D, lw=0.5, zorder=4)
    chain = [("Salmo salar", 67.0), ("Salmo", 62.3), ("Salmonidae", 57.6)]
    for k, (t, yy) in enumerate(chain):
        ax.text(59.5, yy, t, fontsize=5.9, style="italic", va="center", ha="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=AQUA_D, lw=0.6))
        if k:
            a = FancyArrowPatch((59.5, chain[k - 1][1] - 1.2), (59.5, yy + 1.2), arrowstyle="-|>", mutation_scale=5,
                                color=AQUA_D, linewidth=0.8, zorder=6, shrinkA=0, shrinkB=0)
            ax.add_patch(a)
    ax.text(65.2, 62.3, "event: S. salar\nquery: salmonid\nproof: 2 verified\nparent edges", fontsize=5.6,
            va="center", ha="left", zorder=4, linespacing=1.25)
    arrow(ax, (42, 69.5), (42, 75), color=AQUA_D, ls=(0, (3, 2)), label="normalise names", lpos=0.45,
          loff=(1, -1.5), ha="left")
    # query lane
    box(ax, 2, 34, 15, 15, "Query  $q$", "natural-language\nsearch need", "query")
    box(ax, 22, 34, 22, 15, "Query parser", "mandatory conditions\n$C(q)$: role = value,\nexact or clade-inclusive", "proc")
    box(ax, 47.5, 32, 29.5, 17, "One-event matching",
        "$m(e,c)$ = best permitted proof\n$Ev(q,d)=\\mathrm{max}_{e\\in E_d}\\,\\mathrm{min}_{c\\in C(q)}\\,m(e,c)$\nexplicit conflict $v(q,d)\\in\\{0,1\\}$",
        "proc", bsize=5.7)
    box(ax, 79.5, 32, 19, 17, "Score", "M5–M7:\n$S=s_{text}+\\lambda\\,Ev_\\tau$\nM8:\n$S=s_{text}+\\lambda(Ev-\\mu v)$", "proc", bsize=5.7)
    box(ax, 22, 16.5, 22, 14, "First stage", "BM25 (full text) + BGE\n(dense) → reciprocal rank\nfusion: 100 candidates", "proc")
    box(ax, 48, 16.5, 29, 14, "Cross-encoder", "MiniLM-L6 on 3 passages per\npaper → text score $s_{text}(q,d)$\n(M3: text score only, λ = 0)", "proc")
    arrow(ax, (17, 41.5), (22, 41.5))
    arrow(ax, (44, 41.5), (48, 41.5))
    arrow(ax, (77, 40.5), (79.5, 40.5))
    poly(ax, [(9.5, 34), (9.5, 23.5), (22, 23.5)])
    arrow(ax, (44, 23.5), (48, 23.5))
    poly(ax, [(77, 23.5), (89.5, 23.5), (89.5, 32)])
    poly(ax, [(89, 75), (89, 53.5), (66, 53.5), (66, 49)], color=BLUE_D)
    ax.text(90.3, 64, "events of each candidate", fontsize=5.8, style="italic", color=INK2, ha="left", va="center",
            rotation=90)
    poly(ax, [(29, 55), (29, 51.3), (55, 51.3), (55, 49)], color=AQUA_D, ls=(0, (3, 2)))
    ax.text(30.2, 52.0, "ancestry and containment (M7, M8)", fontsize=5.8, style="italic", color=INK2, ha="left",
            va="bottom", zorder=5)
    # output and system key
    box(ax, 28, 1, 70.5, 11.5, "", "", "out")
    ax.text(30, 11.2, "Ranked papers with a proof for every bonus", fontsize=7.2, fontweight="bold", va="top")
    ax.text(30, 7.5, "proof = witnessing event · article spans · link scope ·\nontology edges with source and status · bonus λ or penalty λμ",
            fontsize=6.0, va="top", linespacing=1.25)
    ax.text(30, 2.0, "comparators: M9 zero-shot LLM (no proof) · M6h–M8h on the classifier index",
            fontsize=5.4, va="bottom", color=INK2, style="italic")
    poly(ax, [(94, 32), (94, 12.5)], color="#b4501c")
    ax.add_patch(FancyBboxPatch((2, 1), 23.5, 11.5, boxstyle="round,pad=0,rounding_size=1.4", facecolor="white",
                                edgecolor="#bfbfbf", linewidth=0.6, zorder=3))
    ax.text(3.2, 11.6, "Matched systems", fontsize=6.2, fontweight="bold", va="top", zorder=4)
    ax.text(3.2, 8.9, "M5  values co-occur in any event\nM6  one event, identical values\nM7  M6 + ancestry, containment\n"
                      "M8  M7 + graded, conflict penalty", fontsize=5.1, va="top", linespacing=1.28, zorder=4)
    save(fig, "fig1_pipeline")


def figure_witness():
    """Schematic example of a witness subgraph and of the condition-by-condition verifier."""
    fig = plt.figure(figsize=(W, W * 0.55)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    head = lambda x, t: ax.text(x, 58.6, t, fontsize=7.0, fontweight="bold", va="top", ha="center")
    head(12.5, "Conditions of $q$"); head(46, "Witness subgraph $G_{q,d}$"); head(85, "Condition verifier")
    ys = (45, 31, 17)
    ax.add_patch(Rectangle((26, 9.5), 40, 44, facecolor="#f7f7f7", edgecolor="#bfbfbf", linewidth=0.6, zorder=0))
    ax.text(64.8, 10.6, "asserted by paper $d$", fontsize=5.8, style="italic", color=INK2, ha="right", va="bottom")
    cond = [("$c_1$  disease", "non-small cell\nlung cancer"), ("$c_2$  gene", "EGFR"), ("$c_3$  treatment", "osimertinib")]
    node = [(46, 45, "lung adenocarcinoma"), (39, 31, "EGFR"), (46, 17, "osimertinib")]
    for y, (r, v) in zip(ys, cond):
        ax.add_patch(FancyBboxPatch((2, y - 5), 21, 10, boxstyle="round,pad=0,rounding_size=1.4", facecolor="#f2f2f2", edgecolor=INK2, linewidth=0.8, zorder=3))
        ax.text(12.5, y + 3.7, r, fontsize=6.3, fontweight="bold", ha="center", va="top", zorder=4)
        ax.text(12.5, y - 1.7, v, fontsize=6.0, ha="center", va="center", zorder=4, linespacing=1.1)
    for x, y, t in node:
        ax.text(x, y, t, fontsize=6.2, ha="center", va="center", zorder=5, bbox=dict(boxstyle="round,pad=0.38", fc="#e8f0fc", ec=BLUE_D, lw=0.9))
    arrow(ax, (36.9, 45), (23, 45), color=AQUA_D); ax.text(29.2, 46.0, "is a", fontsize=5.8, style="italic", color=AQUA_D, ha="center", va="bottom")
    arrow(ax, (35.9, 31), (23, 31), color=INK2); ax.text(30.3, 32.0, "same", fontsize=5.8, style="italic", color=INK2, ha="center", va="bottom")
    arrow(ax, (41.0, 17), (23, 17), color=INK2); ax.text(30.8, 18.0, "same", fontsize=5.8, style="italic", color=INK2, ha="center", va="bottom")
    arrow(ax, (44.5, 18.6), (40.0, 29.2), color=BLUE_D); ax.text(43.4, 24.6, "inhibits", fontsize=5.8, style="italic", color=BLUE_D, ha="left", va="center")
    arrow(ax, (51.0, 18.0), (52.5, 43.2), color=BLUE_D, rad=0.25); ax.text(56.6, 31, "treats", fontsize=5.8, style="italic", color=BLUE_D, ha="left", va="center")
    fac = [r"$P(c_1\mid d,G)$", r"$P(c_2\mid d,G,c_1)$", r"$P(c_3\mid d,G,c_1,c_2)$"]
    for k, (y, t) in enumerate(zip(ys, fac)):
        ax.add_patch(FancyBboxPatch((72, y - 4), 26, 8, boxstyle="round,pad=0,rounding_size=1.4", facecolor="white", edgecolor=INK2, linewidth=0.8, zorder=3))
        ax.text(85, y, t, fontsize=6.8, ha="center", va="center", zorder=4)
        if k:
            ax.text(85, y + 7, r"$\times$", fontsize=8, ha="center", va="center", zorder=4)
        arrow(ax, (66, y), (72, y), color=INK2)
    ax.add_patch(FancyBboxPatch((2, 0.8), 96, 6.2, boxstyle="round,pad=0,rounding_size=1.4", facecolor="#fff0e6", edgecolor="#b4501c", linewidth=0.9, zorder=3))
    ax.text(50, 3.9, "Ranking: text scores $+$ verifier $+$ links, relations and conjunctive PageRank;  $G_{q,d}$ is returned as the explanation", fontsize=6.0, ha="center", va="center", zorder=4)
    arrow(ax, (85, 13), (85, 7), color="#b4501c"); arrow(ax, (46, 9.5), (46, 7), color="#b4501c")
    save(fig, "fig_witness")


# ------------------------------------------------------------------------------------------------ data figures
def figure_collection():
    m = macros("census.tex")
    strata = [("Shrimp", num(m["censusshrimp"])), ("Atlantic salmon", num(m["censussalmon"])),
              ("Tuna", num(m["censustuna"])), ("Capture fisheries", num(m["censuscapture"]))]
    route = rows(m["collectionrows"].replace("\\midrule", ""))
    pub = []
    for lab, n in route:
        lab = lab.replace("\\quad", "").strip()
        if lab.startswith("excluded:"):
            pub.append((lab.replace("excluded: ", "").replace("title/abstract", "title or abstract"), num(n), False))
        elif lab == "eligible" and not any(x[2] for x in pub):
            pub.append(("eligible", num(n), True))
        if lab.startswith("PMC route"):
            break
    screened = num(route[0][1])
    pmc_screened = num(next(n for lab, n in route if lab.startswith("PMC route")))
    pmc_elig = num([n for lab, n in route if lab.strip().endswith("eligible")][1])
    probe = num(next(n for lab, n in route if lab.startswith("Probe")))
    total = num(m["censusN"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained")
    ys = range(len(strata))[::-1]
    a.barh(list(ys), [n for _, n in strata], height=0.55, color=BLUE)
    for y, (lab, n) in zip(ys, strata):
        a.text(n + 4, y, f"{n:.0f}", va="center", fontsize=6.8)
    a.set_yticks(list(ys), [lab for lab, _ in strata])
    a.set_xlim(0, 290)
    a.set_xlabel("Eligible articles")
    a.set_title(f"(a) Eligible corpus by stratum (n = {total:.0f})", loc="left", fontsize=7.5, fontweight="bold")
    clean_axes(a)
    pub.sort(key=lambda x: (not x[2], -x[1]))
    yb = range(len(pub))[::-1]
    b.barh(list(yb), [n for _, n, _ in pub], height=0.55, color=[BLUE if e else "#8c8c8c" for _, _, e in pub])
    for y, (lab, n, e) in zip(yb, pub):
        b.text(n + 8, y, f"{n:,.0f}", va="center", fontsize=6.8)
    import textwrap
    b.set_yticks(list(yb), [textwrap.fill(lab[0].upper() + lab[1:], 24) for lab, _, _ in pub], fontsize=6.4)
    b.set_xlim(0, 700)
    b.set_title(f"(b) PubMed route: {screened:,.0f} records", loc="left", fontsize=7.5, fontweight="bold")
    clean_axes(b)
    b.set_xlabel("Records")
    save(fig, "fig_collection")


def figure_extraction():
    c, p = macros("census.tex"), macros("probe_v2.tex")
    norm = {"capture\\_intent": "intended capture", "denied (negated)": "denied (negated)"}
    ev_c = {norm.get(r[0], r[0]): num(r[1]) for r in rows(c["censusextractionrows"])}
    ev_p = {norm.get(r[0], r[0]): num(r[1]) for r in rows(p["extractionrows"])}
    types = ["observation", "rearing", "capture", "transfer", "intended capture", "landing", "denied (negated)"]
    tc, tp = sum(ev_c.values()), sum(ev_p.values())
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    y = list(range(len(types)))[::-1]
    h = 0.36
    sc = [100 * ev_c.get(t, 0) / tc for t in types]
    sp = [100 * ev_p.get(t, 0) / tp for t in types]
    a.barh([v + h / 2 for v in y], sc, height=h, color=BLUE, label=f"Eligible corpus ({tc:,.0f} events)")
    a.barh([v - h / 2 for v in y], sp, height=h, color=ORANGE, label=f"32-article probe ({tp:,.0f} typed events)")
    for v, t, x1, x2 in zip(y, types, sc, sp):
        a.text(x1 + 1, v + h / 2, f"{x1:.0f}", va="center", fontsize=6.2)
        a.text(x2 + 1, v - h / 2, f"{x2:.0f}" if t in ev_p else "not reported", va="center", fontsize=6.2,
               color=INK if t in ev_p else INK2)
    a.set_yticks(y, [t[0].upper() + t[1:] for t in types])
    a.set_xlim(0, 62)
    a.set_xlabel("Share of events (%)")
    a.set_title("(a) Event types", loc="left", fontsize=7.5, fontweight="bold")
    a.legend(loc="upper center", bbox_to_anchor=(0.4, -0.25), frameon=False, fontsize=6.2, handlelength=1.0, ncol=1)
    clean_axes(a)
    src = ["explicit", "coordinated", "linked-paragraph", "linked-section", "linked-document"]
    rc = {r[0]: num(r[2]) for r in rows(c["censusassertionrows"])}
    rp = {r[0]: num(r[2]) for r in rows(p["assertionrows"])}
    for yy, d in ((1, rc), (0, rp)):
        left = 0
        for k, sname in enumerate(src):
            v = d.get(sname, 0)
            b.barh(yy, v - 0.6, left=left, height=0.5, color=RAMP[k])
            if v >= 7:
                b.text(left + v / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=6.2,
                       color="white" if k < 3 else INK)
            left += v
    b.set_yticks([1, 0], ["Eligible\ncorpus", "32-article\nprobe"])
    b.set_xlim(0, 100)
    b.set_ylim(-0.6, 1.6)
    b.set_xlabel("Share of role assertions (%)")
    b.set_title("(b) Source of role assertions", loc="left", fontsize=7.5, fontweight="bold")
    handles = [Rectangle((0, 0), 1, 1, color=RAMP[k]) for k in range(len(src))]
    b.legend(handles, src, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=3, frameon=False, fontsize=6.2,
             handlelength=1.0, columnspacing=0.8)
    for sname in ("top", "right", "left"):
        b.spines[sname].set_visible(False)
    b.tick_params(axis="y", length=0)
    save(fig, "fig_extraction")


PROBE_LABEL = {"P01": "P01 Atlantic salmon, tanks", "P02": "P02 salmonids, tanks", "P03": "P03 whiteleg shrimp, ponds",
               "P04": "P04 penaeid shrimp", "P05": "P05 yellowfin, longline", "P06": "P06 albacore, Atlantic",
               "P07": "P07 salmonid family", "P08": "P08 no explicit condition"}


def figure_probes():
    m = macros("census.tex")
    data = []
    for r in rows(m["censusrows"]):
        w10 = [num(x) for x in r[5].split("$\\to$")]
        c10 = [num(x) for x in r[6].split("$\\to$")]
        data.append({"q": r[0], "direct": num(r[1]), "m7": num(r[2]), "inf": num(r[3]), "conf": num(r[4]),
                     "w10": w10, "c10": c10})
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]}, layout="constrained")
    y = list(range(len(data)))[::-1]
    h = 0.34
    for yy, d in zip(y, data):
        a.barh(yy + h / 2, d["direct"], height=h, color=BLUE)
        a.barh(yy + h / 2, d["inf"], left=d["direct"] + (0.8 if d["inf"] and d["direct"] else 0), height=h, color=AQUA)
        a.barh(yy - h / 2, d["conf"], height=h, color=ORANGE)
        if d["m7"]:
            a.text(d["m7"] + 1.2, yy + h / 2, f"{d['m7']:.0f}", va="center", fontsize=6.2)
        if d["conf"]:
            a.text(d["conf"] + 1.2, yy - h / 2, f"{d['conf']:.0f}", va="center", fontsize=6.2)
    a.set_yticks(y, [PROBE_LABEL[d["q"]] for d in data], fontsize=6.6)
    a.set_xlim(0, 82)
    a.set_xlabel("Candidate papers (of 100)")
    a.set_title("(a) Candidates with a witness or conflict", loc="left", fontsize=7.5, fontweight="bold")
    ha_ = [Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA, ORANGE)]
    clean_axes(a)
    for yy, d in zip(y, data):
        for (v0, v1), col, off in ((d["w10"], BLUE, 0.17), (d["c10"], ORANGE, -0.17)):
            b.plot([v0, v1], [yy + off] * 2, color=col, lw=1.4, zorder=2, alpha=0.9)
            b.scatter([v0], [yy + off], s=26, facecolor="white", edgecolor=col, linewidth=1.2, zorder=3)
            b.scatter([v1], [yy + off], s=26, facecolor=col, edgecolor="white", linewidth=0.8, zorder=4)
    b.set_xlim(-0.6, 10.6)
    b.set_xticks(range(0, 11, 2))
    b.set_xlabel("Papers in the top ten")
    b.set_title("(b) Top ten: M3 → M7, M8", loc="left", fontsize=7.5, fontweight="bold")
    from matplotlib.lines import Line2D
    hb_ = [Line2D([], [], marker="o", color=BLUE, mfc="white", lw=0, ms=4.5),
           Line2D([], [], marker="o", color=BLUE, lw=1.4, ms=4.5),
           Line2D([], [], marker="o", color=ORANGE, lw=1.4, ms=4.5)]
    fig.legend(ha_ + hb_, ["(a) direct witness", "(a) witness via inference", "(a) explicit conflict",
                           "(b) M3, text only", "(b) witnessed, M7", "(b) conflicting, M8"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=6.2, handlelength=1.3, columnspacing=1.0)
    clean_axes(b)
    b.tick_params(axis="y", length=0)
    save(fig, "fig_probes")


def figure_roles():
    m = macros("roles.tex")
    data = []
    for r in rows(m["roletablerows"]):
        role = re.sub(r"\\role\{(.*?)\}", r"\1", r[0])
        p = None if r[3].strip() == "--" else num(r[3])
        data.append((role, int(num(r[1])), int(num(r[2])), p, num(r[4])))
    data.sort(key=lambda x: -x[1])
    summ = [("all labelled units", f"n = {m['roleGoldRoles']}", num(m["roleP"]), num(m["roleR"]), None, None),
            (f"{m['roleTestArticles']} test articles", "", num(m["roleTestP"]), num(m["roleTestR"]), None, None),
            ("all candidate sentences", f"≈{m['rolePopRoles']}", num(m["rolePopP"]), num(m["rolePopR"]),
             (num(m["rolePopPlo"]), num(m["rolePopPhi"])), (num(m["rolePopRlo"]), num(m["rolePopRhi"])))]
    fig, ax = plt.subplots(figsize=(W, 3.1), layout="constrained")
    n = len(data) + len(summ) + 1
    ys = list(range(n))[::-1]
    labels = []
    for k, (role, ng, npred, p, r) in enumerate(data):
        y = ys[k]
        if p is not None:
            ax.scatter([p], [y + 0.2], s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3, marker="o")
        ax.scatter([r], [y - 0.2], s=26, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3, marker="D")
        labels.append(f"{role}  (n = {ng})")
    labels.append("")
    for k, (lab, ng, p, r, pci, rci) in enumerate(summ):
        y = ys[len(data) + 1 + k]
        if pci:
            ax.plot(pci, [y + 0.2] * 2, color=BLUE, lw=1.0, zorder=2)
            ax.plot(rci, [y - 0.2] * 2, color=ORANGE, lw=1.0, zorder=2)
        ax.scatter([p], [y + 0.2], s=28, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3, marker="o")
        ax.scatter([r], [y - 0.2], s=28, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3, marker="D")
        labels.append(lab[0].upper() + lab[1:] + (f"  ({ng if ng.startswith('n') else 'n ' + ng})" if ng else ""))
    ax.axhline(ys[len(data)], color="#bfbfbf", lw=0.6)
    ax.set_yticks(ys, labels, fontsize=6.6)
    for t in ax.get_yticklabels()[len(data) + 1:]:
        t.set_fontweight("bold")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Precision (circle) and recall (diamond) of the rule-based role assertions")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", color=BLUE, lw=0, ms=5), Line2D([], [], marker="D", color=ORANGE, lw=0, ms=4.6)],
              ["precision", "recall"], loc="lower right", frameon=False, fontsize=6.4, bbox_to_anchor=(1.0, 0.28))
    clean_axes(ax)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_roles")


def figure_learned():
    J = json.loads((REPO / "annotations" / "roles" / "kaggle_run4_results.json").read_text())
    S, R = dict(J["systems"]), J["rules"]
    L = REPO / "annotations" / "roles" / "kaggle_run5_llm_results.json"      # guideline-prompted LLM (run 5)
    if L.exists():
        S.update(json.loads(L.read_text())["systems"])
    order = [("text", "DeBERTa-v3-base"), ("text+hybrid", "  + rules first"), ("design", "DeBERTa, design weights"),
             ("design+hybrid", "  + rules first"), ("biomed", "BiomedBERT"), ("biomed+ensemble", "  + five-seed ensemble"),
             ("biomed+hybrid", "  + rules first"), ("biomed+hybrid_ensemble", "  + rules first, ensemble")]
    order += [(k, lab) for k, lab in (("llm0shot", "Qwen2.5-7B LLM, guideline"), ("llm8shot", "  + eight examples")) if k in S]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained")
    y = list(range(len(order)))[::-1]
    for yy, (k, lab) in zip(y, order):
        for est, col, off, mk in (("test", ORANGE, 0.16, "o"), ("population", BLUE, -0.16, "o")):
            d = S[k][est]
            base = R["test"]["f1"] if est == "test" else R["population"]["f1"]
            lo, hi = d["minus_rules_ci95"]
            mid = d["f1_mean"] - base
            a.plot([lo, hi], [yy + off] * 2, color=col, lw=1.3, zorder=2)
            a.scatter([mid], [yy + off], s=24, color=col, edgecolor="white", linewidth=0.8, zorder=3, marker=mk)
    a.axvline(0, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    n_llm = sum(k.startswith("llm") for k, _ in order)
    if n_llm:
        a.axhline(n_llm - 0.5, color=GRID, lw=0.8, zorder=1)
    a.text(0.005, y[0] + 0.75, "rules", fontsize=6.2, color=INK2, ha="left", va="bottom")
    a.set_yticks(y, [lab for _, lab in order], fontsize=6.6)
    a.set_ylim(-0.6, len(order) - 0.15)
    a.set_xlabel("ΔF1 relative to the rules (95% CI)")
    a.set_title("(a) Gain over the rules", loc="left", fontsize=7.5, fontweight="bold")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=ORANGE, lw=1.3, ms=4.2), Line2D([], [], marker="o", color=BLUE, lw=1.3, ms=4.2)],
             ["first sample (232 test units)", "all candidate sentences"], loc="upper center", frameon=False,
             fontsize=6.1, bbox_to_anchor=(0.35, -0.2), ncol=1)
    clean_axes(a)
    a.tick_params(axis="y", length=0)
    # precision-recall plane
    import numpy as np
    rr = np.linspace(0.05, 1, 300)
    for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        pp = f * rr / (2 * rr - f)
        ok = (pp > 0) & (pp <= 1.0)
        b.plot(rr[ok], pp[ok], color=GRID, lw=0.6, zorder=1)
        if f >= 0.5:
            b.text(0.99, f / (2 - f) + 0.008, f"{f:.1f}", fontsize=5.6, color="#8c8c8c", ha="right", va="bottom")
    b.text(0.02, 0.31, "grey curves: equal F1\n(0.3, 0.4 … 0.8)", fontsize=5.6, color="#8c8c8c", ha="left", va="bottom")
    fam = {"text": BLUE, "design": "#8c8c8c", "biomed": AQUA, "llm0shot": VIOLET, "llm8shot": VIOLET}
    mk = {"": "o", "+hybrid": "D", "+ensemble": "s", "+hybrid_ensemble": "^"}
    for k in S:
        if k == "llm8shot":
            d = S[k]["population"]
            b.scatter([d["recall_mean"]], [d["precision_mean"]], s=26, marker="o", facecolor="white", edgecolor=VIOLET,
                      linewidth=1.0, zorder=3)
            continue
        f, mode = (k.split("+", 1) + [""])[:2]
        mode = "+" + mode if mode else ""
        d = S[k]["population"]
        b.scatter([d["recall_mean"]], [d["precision_mean"]], s=28 if mode != "+hybrid" else 34, marker=mk[mode],
                  color=fam[f], edgecolor="white", linewidth=0.8, zorder=3)
    rp = R["population"]
    b.scatter([rp["recall"]], [rp["precision"]], s=34, marker="X", color=INK, edgecolor="white", linewidth=0.6, zorder=3)
    b.annotate("rules", (rp["recall"], rp["precision"]), xytext=(6, -2), textcoords="offset points", fontsize=6.2)
    if "llm0shot" in S:
        dl = S["llm0shot"]["population"]
        b.annotate("LLM", (dl["recall_mean"], dl["precision_mean"]), xytext=(-4, -11), textcoords="offset points",
                   fontsize=6.2, color=VIOLET, ha="right")
    best = S["biomed+hybrid"]["population"]
    b.annotate("BiomedBERT,\nrules first", (best["recall_mean"], best["precision_mean"]), xytext=(-48, 10),
               textcoords="offset points", fontsize=6.2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    b.set_xlim(0, 1)
    b.set_ylim(0.3, 1.0)
    b.set_xlabel("Recall, all candidate sentences")
    b.set_ylabel("Precision")
    b.set_title("(b) Precision and recall", loc="left", fontsize=7.5, fontweight="bold")
    hs = [Line2D([], [], marker="o", color=fam[f], lw=0, ms=4.4) for f in ("text", "design", "biomed", "llm0shot")]
    hs += [Line2D([], [], marker=mk[m_], color=INK2, lw=0, ms=4.2) for m_ in ("", "+hybrid", "+ensemble", "+hybrid_ensemble")]
    b.legend(hs, ["DeBERTa", "DeBERTa, design w.", "BiomedBERT", "LLM (open: 8-shot)", "classifier", "rules first",
                  "ensemble", "rules first, ens."], loc="upper center", frameon=False, fontsize=5.6, ncol=2, handlelength=0.8,
             columnspacing=0.6, bbox_to_anchor=(0.45, -0.2))
    clean_axes(b, grid="both")
    save(fig, "fig_learned")


if __name__ == "__main__":
    figure_pipeline()
    figure_witness()
    figure_collection()
    figure_extraction()
    figure_probes()
    figure_roles()
    figure_learned()
