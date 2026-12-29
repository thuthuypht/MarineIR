"""Result figures of the article and the supplement, drawn from the row macros in evidence/*.tex (generated from the logs).

python evidence/make_result_figures.py [name ...]      writes PDF and 600-dpi PNG next to this file
Colours and type follow make_figures.py (blue, orange, aqua; validated for colour-vision deficiency); marker shape repeats the colour.
A filled marker means that the 95% interval excludes zero.
"""
import re
import sys

import matplotlib.pyplot as plt
from make_figures import AQUA, BLUE, GRID, HERE, INK, INK2, ORANGE, save

EV = HERE
W = 4.92                       # text width in inches
STY = [(BLUE, "o"), (ORANGE, "D"), (AQUA, "s")]


def macro(f, name):
    s = (EV / f).read_text(encoding="utf-8"); i = s.index("\\newcommand{\\%s}{" % name) + len("\\newcommand{\\%s}{" % name); d, j = 1, i
    while d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i:j - 1].lstrip("%\n")


def plain(t):
    t = re.sub(r"\$\^\{\\dagger\}\$|\\newline|\\addlinespace|\\textbf|\\midrule", " ", t)
    for a, b in (("$+$", "+"), ("$-$", "\u2212"), ("vs.\\ ", "vs. "), ("$s_{+}$", "$s_{+}$"), ("$s_{\\wedge}$", "$s_{\\wedge}$"), ("\\ +", "  +"), ("$^{a}$", "$^{a}$"), ("--", "\u2013")):
        t = t.replace(a, b)
    return re.sub(r"[ \t\n]+", " ", re.sub(r"(?<!_)\{([^{}$]*)\}", r"\1", t)).strip()


def table(f, name):
    """rows as lists of plain cells; None where the table has a gap"""
    out = []
    for r in re.split(r"\\\\", macro(f, name)):
        if "\\addlinespace" in r or "\\midrule" in r:
            out.append(None)
        c = [plain(x) for x in r.split("&")]
        if c[0]:
            out.append(c)
    return out


def ci(t):
    m = re.search(r"([+\u2212]?\d\.\d+) \[([+\u2212]?\d\.\d+), ([+\u2212]?\d\.\d+)\]", t)
    return tuple(float(x.replace("\u2212", "-")) for x in m.groups()) if m else None


def axes(ax, x0=None):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bfbfbf"); ax.tick_params(axis="y", length=0, pad=3); ax.tick_params(axis="x", colors=INK2, labelsize=6.2, length=2); ax.grid(axis="x", color=GRID, lw=0.4); ax.set_axisbelow(True)
    if x0 is not None:
        ax.axvline(x0, color="#7a7a7a", lw=0.7, zorder=1)


def positions(rows, step=1.0, gap=0.55):
    ys, y = [], 0.0
    for r in rows:
        if r is None:
            y -= gap; continue
        ys.append(y); y -= step
    return ys


def forest(ax, rows, cols, styles=STY, xlim=None, spread=0.24, label=True, names=None, size=3.4, bold_first=False):
    """rows: [label, cell, cell ...]; cols: indices of the cells drawn as series"""
    body = [r for r in rows if r]; ys = positions(rows); n = len(cols)
    for r, y in zip(body, ys):
        for k, c in enumerate(cols):
            v = ci(r[c]) if c < len(r) else None
            if v:
                col, mk = styles[k]; yy = y + spread * ((n - 1) / 2 - k); sig = v[1] > 0 or v[2] < 0
                ax.plot(v[1:], [yy, yy], color=col, lw=1.1, solid_capstyle="round", zorder=2); ax.plot(v[0], yy, mk, ms=size, mfc=col if sig else "white", mec=col, mew=0.9, zorder=3)
    axes(ax, 0.0); ax.set_yticks(ys); ax.set_yticklabels([(names or {}).get(r[0], r[0]) for r in body] if label else [""] * len(ys), fontsize=6.3, color=INK); ax.set_ylim(ys[-1] - 0.6, 0.6)
    if bold_first and label:
        ax.get_yticklabels()[0].set_fontweight("bold")
    if xlim:
        ax.set_xlim(*xlim)
    return ys


def dots(ax, rows, cols, styles=STY, xlim=None, names=None, size=3.8, join=True):
    body = [r for r in rows if r]; ys = positions(rows)
    for r, y in zip(body, ys):
        v = [float(r[c]) if c < len(r) and re.fullmatch(r"\d\.\d+", r[c]) else None for c in cols]; ok = [x for x in v if x is not None]
        if join and len(ok) > 1:
            ax.plot([min(ok), max(ok)], [y, y], color="#c9c9c9", lw=1.0, zorder=1)
        for x, (col, mk) in zip(v, styles):
            if x is not None:
                ax.plot(x, y, mk, ms=size, mfc=col, mec="white", mew=0.5, zorder=3)
    axes(ax); ax.set_yticks(ys); ax.set_yticklabels([(names or {}).get(r[0], r[0]) for r in body], fontsize=6.3, color=INK); ax.set_ylim(ys[-1] - 0.6, 0.6)
    if xlim:
        ax.set_xlim(*xlim)
    return ys


def key(ax, items, loc="lower right", anchor=None, ncol=1, styles=STY, line=False, **kw):
    h = [plt.Line2D([], [], color=c, marker=m, ms=3.8, lw=1.1 if line else 0, mec="white" if not line else c, mew=0.5) for (c, m), _ in zip(styles, items)]
    ax.legend(h, items, loc=loc, bbox_to_anchor=anchor, fontsize=6.2, frameon=False, ncol=ncol, handletextpad=0.4, columnspacing=1.2, labelspacing=0.3, borderaxespad=0.2, **kw)


def side(ax, ys, texts, x, color=INK2, head=None, size=5.7):
    for y, t in zip(ys, texts):
        ax.text(x, y, t, transform=ax.get_yaxis_transform(), fontsize=size, color=color, va="center", ha="left", clip_on=False)
    if head:
        ax.text(x, 0.95, head, transform=ax.get_yaxis_transform(), fontsize=size, color=INK, va="center", ha="left", clip_on=False)


XL = "Difference in nDCG@10"


def marine():
    r = table("judge.tex", "jConRows"); f, ax = plt.subplots(1, 3, figsize=(W, 1.85), sharey=False); f.subplots_adjust(left=0.185, right=0.995, top=0.905, bottom=0.185, wspace=0.09)
    for k, (a, t) in enumerate(zip(ax, ("Phi-4 (primary judge)", "Llama-3.1-8B", "Granite-3.3-8B"))):
        forest(a, r, [k + 1], xlim=(-0.29, 0.26), label=k == 0, bold_first=True); a.set_title(t, fontsize=6.8, color=INK, pad=3); a.set_xticks([-0.2, 0, 0.2])
    ax[1].set_xlabel(XL, fontsize=6.6, color=INK); save(f, "fig_marine_contrasts")


def pm():
    r = table("pm.tex", "pmConRows"); j = table("pm.tex", "pmJudgeRows"); f = plt.figure(figsize=(W, 2.05)); a = f.add_axes([0.265, 0.16, 0.285, 0.70]); b = f.add_axes([0.70, 0.155, 0.295, 0.70])
    short = {"M7\u2212M6, subclass inference (primary)": "M7\u2212M6 subclasses (primary)", "M6\u2212M5, sentence binding": "M6\u2212M5 sentence binding", "M7\u2212M3, evidence term": "M7\u2212M3 evidence term", "M9\u2212M3, LLM reranker": "M9\u2212M3 LLM reranker", "M9\u2212M7, LLM vs evidence": "M9\u2212M7 LLM vs. evidence", "M9ev\u2212M9, evidence on LLM": "M9ev\u2212M9 evidence on LLM",
             "M7\u2212M6n, subclasses vs string": "M7\u2212M6n subclasses vs. string", "M5i\u2212M5, subclasses, no binding": "M5i\u2212M5 subclasses, no binding"}
    forest(a, r, [1, 3], xlim=(-0.075, 0.1), names=short, bold_first=True); a.set_xticks([-0.05, 0, 0.05, 0.1]); forest(b, j, [1, 2, 3], xlim=(-0.09, 0.2)); b.set_xticks([0, 0.1, 0.2])
    key(a, ["main profile", "strong profile"], loc="lower center", anchor=(0.4, 1.0), ncol=2, line=True); key(b, ["human", "Phi-4", "Llama"], loc="lower center", anchor=(0.42, 1.0), ncol=3, line=True)
    for x, t in ((a, "(a)"), (b, "(b)")):
        x.set_xlabel(XL, fontsize=6.6, color=INK)
    f.text(0.005, 0.915, "(a)", fontsize=7, color=INK); f.text(0.60, 0.915, "(b)", fontsize=7, color=INK); save(f, "fig_pm_contrasts")


def wg_systems():
    r = table("graph.tex", "wgSysRows"); f, a = plt.subplots(figsize=(W, 2.25)); f.subplots_adjust(left=0.375, right=0.985, top=0.93, bottom=0.125)
    dots(a, r, [1, 3], xlim=(0.32, 0.72)); a.set_xlabel("nDCG@10", fontsize=6.6, color=INK); key(a, ["development, 120 topics of 2017\u20132019", "test, 31 topics of 2020"], loc="lower center", anchor=(0.42, 1.0), ncol=2); save(f, "fig_wg_systems")


def wg_contrasts():
    r = table("graph.tex", "wgConRows"); f, a = plt.subplots(figsize=(W, 2.2)); f.subplots_adjust(left=0.355, right=0.83, top=0.915, bottom=0.145)
    ys = forest(a, r, [1, 3], xlim=(-0.09, 0.28), bold_first=True); a.set_xlabel(XL, fontsize=6.6, color=INK); key(a, ["development", "test (confirmatory)"], loc="lower center", anchor=(0.45, 1.0), ncol=2, line=True)
    b = [x for x in r if x]; side(a, ys, [x[2] for x in b], 1.02, head="$p$ dev."); side(a, ys, [x[4] for x in b], 1.18, color=INK, head="$p$ test"); save(f, "fig_wg_contrasts")


def probe():
    g = lambda n: float(macro("graph.tex", n).replace("$-$", "-").replace("$+$", "")); f, a = plt.subplots(figsize=(W, 0.98)); f.subplots_adjust(left=0.2, right=0.80, top=0.84, bottom=0.31); ys = [0, -1, -2]; N = ("Disease", "Gene", "Treatment")
    for y, n in zip(ys, N):
        own, oth = g(f"wgProbe{n}Own"), g(f"wgProbe{n}Others"); a.plot([own, oth], [y, y], color="#c9c9c9", lw=1.0, zorder=1); a.plot(own, y, "D", ms=4, mfc=ORANGE, mec="white", mew=0.5, zorder=3); a.plot(oth, y, "o", ms=4, mfc=BLUE, mec="white", mew=0.5, zorder=3)
    axes(a, 0.0); a.set_yticks(ys); a.set_yticklabels([f"{n} fact denied" for n in N], fontsize=6.3, color=INK); a.set_ylim(-2.6, 0.6); a.set_xlim(-38, 1.5); a.set_xlabel("Mean change in the log-odds of a condition", fontsize=6.6, color=INK)
    key(a, ["the denied condition", "the other conditions"], loc="lower center", anchor=(0.45, 1.0), ncol=2, styles=[STY[1], STY[0]]); side(a, ys, [f"{macro('graph.tex', f'wgProbe{n}Most')}% of pairs" for n in N], 1.03, color=INK); save(f, "fig_probe")


def sup_systems():
    r = table("sup.tex", "supSysRows"); f, a = plt.subplots(figsize=(W, 1.92)); f.subplots_adjust(left=0.37, right=0.985, top=0.915, bottom=0.145)
    dots(a, r, [1, 3], xlim=(0.34, 0.64), names={x[0]: x[0].replace("+ verifier", "Text comb. + verifier") for x in r if x}); a.set_xlabel("nDCG@10", fontsize=6.6, color=INK); key(a, ["development, 31 topics of 2020", "test, 39 Genomics topics"], loc="lower center", anchor=(0.42, 1.0), ncol=2); save(f, "fig_sup_systems")


def sup_contrasts():
    m = lambda n: plain(macro("sup.tex", n)); r = [[x[0], x[2], x[3]] if x else None for x in table("sup.tex", "supConRows")]
    names = {"Condition verifier added to the text combination (primary)": "Verifier added to text comb. (primary)", "Condition labels and facts in the combination": "Labels and facts in the combination", "Condition verifier vs. trained cross-encoder": "Cond. verifier vs. trained cross-enc."}
    extra = [None, ["Paper rule on the untrained cross-encoder", f"{m('supRuleVCe')} [{m('supRuleVCelo')}, {m('supRuleVCehi')}]", m("supRuleVCep").replace("$<$", "<") + "*"], None] + [[t, f"{m('sup' + k)} [{m('sup' + k + 'lo')}, {m('sup' + k + 'hi')}]", m("sup" + k + "p") + "*"] for t, k in (("BM25 added to text comb.", "PhBm"), ("Qwen3-Reranker added to text comb.", "PhQw"), ("Paper rule added to text comb.", "PhRu"))]
    rows = r + extra; f, a = plt.subplots(figsize=(W, 2.22)); f.subplots_adjust(left=0.375, right=0.90, top=0.915, bottom=0.14); body = [x for x in rows if x]; ys = positions(rows); xt = (-0.075, 0.132)
    n = len([x for x in r if x])
    for idx, (sel, st) in enumerate(((range(0, n), STY[1]), (range(n, n + 1), STY[0]), (range(n + 1, len(body)), ("#8c8c8c", "s")))):
        for i in sel:
            v = ci(body[i][1]); sig = v[1] > 0 or v[2] < 0; a.plot(v[1:], [ys[i]] * 2, color=st[0], lw=1.1, solid_capstyle="round", zorder=2); a.plot(v[0], ys[i], st[1], ms=3.6, mfc=st[0] if sig else "white", mec=st[0], mew=0.9, zorder=3)
    axes(a, 0.0); a.set_yticks(ys); a.set_yticklabels([names.get(x[0], x[0]) for x in body], fontsize=6.3, color=INK); a.get_yticklabels()[0].set_fontweight("bold"); a.set_ylim(ys[-1] - 0.6, 0.75); a.set_xlim(*xt); a.set_xlabel(XL, fontsize=6.6, color=INK)
    side(a, ys, [x[2] for x in body], 1.03, color=INK, head=None); a.text(1.03, 0.85, "$p$", transform=a.get_yaxis_transform(), fontsize=5.9, color=INK, va="center"); h = [plt.Line2D([], [], color=c, marker=k, ms=3.6, lw=1.1, mfc=c) for c, k in (STY[1], STY[0], ("#8c8c8c", "s"))]
    a.legend(h, ["planned", "declared descriptive", "exploratory, after the test"], loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, fontsize=6.0, frameon=False, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2); save(f, "fig_sup_contrasts")


# ---- supplement
def s_ablation():
    r = table("graph.tex", "wgAblRows"); f, a = plt.subplots(figsize=(W, 2.15)); f.subplots_adjust(left=0.365, right=0.645, top=0.915, bottom=0.15); ys = forest(a, r, [1, 2], xlim=(-0.027, 0.034)); a.set_xticks([-0.02, 0, 0.02]); a.set_xlabel(XL, fontsize=6.6, color=INK)
    key(a, ["development", "test"], loc="lower center", anchor=(0.45, 1.0), ncol=2, line=True); b = [x for x in r if x]; side(a, ys, [x[1] for x in b], 1.03, size=5.4); side(a, ys, [x[2] for x in b], 1.68, size=5.4, color=INK); a.text(1.03, 0.95, "development", transform=a.get_yaxis_transform(), fontsize=5.6); a.text(1.68, 0.95, "test", transform=a.get_yaxis_transform(), fontsize=5.6); save(f, "fig_s_ablation")


def heat(ax, rows, cols, heads, best=True):
    body = [r for r in rows if r]; ys = positions(rows, gap=0.35); from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#84b9f3", "#2370cd"]); vals = [[float(r[c]) for c in cols] for r in body]; lo, hi = min(map(min, vals)), max(map(max, vals)); top = [max(v[k] for v in vals) for k in range(len(cols))]
    for y, v in zip(ys, vals):
        for k, x in enumerate(v):
            q = (x - lo) / (hi - lo); ax.add_patch(plt.Rectangle((k + 0.02, y - 0.46), 0.96, 0.92, fc=cm(q), ec="none")); ax.text(k + 0.5, y, f"{x:.3f}", ha="center", va="center", fontsize=5.9, color="white" if q > 0.72 else INK, fontweight="bold" if best and x == top[k] else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(0, len(cols)); ax.set_ylim(ys[-1] - 0.55, 0.55); ax.set_yticks(ys); ax.set_yticklabels([r[0].replace("+ verifier", "Text comb. + verifier") for r in body], fontsize=6.3, color=INK); ax.tick_params(length=0, pad=3); ax.set_xticks([k + 0.5 for k in range(len(cols))]); ax.set_xticklabels(heads, fontsize=6.3, color=INK); ax.xaxis.tick_top()


def s_templates():
    f, a = plt.subplots(figsize=(W, 2.45)); f.subplots_adjust(left=0.375, right=0.985, top=0.93, bottom=0.02); heat(a, table("sup.tex", "supTplRows"), [1, 2, 3, 4], ["Gene\u2013disease", "Gene\u2013process", "Gene\u2013gene", "Mutation"]); save(f, "fig_s_templates")


def s_controls():
    r = table("sup.tex", "supPhRows"); f = plt.figure(figsize=(W, 1.6)); a = f.add_axes([0.255, 0.05, 0.27, 0.83]); b = f.add_axes([0.55, 0.22, 0.235, 0.64]); heat(a, r, [1, 2, 3], ["0.25", "0.5", "1"], best=False); f.text(0.39, 0.985, "weight of the added score", fontsize=6.2, ha="center", color=INK)
    a.set_position([0.255, 0.22, 0.27, 0.64]); ys = forest(b, r, [4], xlim=(-0.02, 0.075), label=False); b.set_ylim(a.get_ylim()); b.set_xticks([0, 0.03, 0.06]); b.set_xlabel("Difference at weight 0.5", fontsize=6.3, color=INK); side(b, ys, [x[4] for x in r if x], 1.03, size=5.4, color=INK); save(f, "fig_s_controls")


def s_marine():
    r = table("graph.tex", "wgMarRows"); c = table("graph.tex", "wgMarConRows"); f = plt.figure(figsize=(W, 2.45)); a = f.add_axes([0.30, 0.60, 0.42, 0.33]); b = f.add_axes([0.30, 0.13, 0.30, 0.33])
    heat(a, r, [1, 2, 3, 4], ["Phi-4, test", "Phi-4, all", "Llama, test", "Llama, all"]); ys = forest(b, c, [1, 2], xlim=(-0.25, 0.38), styles=[STY[1], STY[2]]); b.set_xticks([-0.2, 0, 0.2]); b.set_xlabel(XL + ", all questions", fontsize=6.3, color=INK); side(b, ys, [x[1] for x in c], 1.03, size=5.4); side(b, ys, [x[2] for x in c], 1.68, size=5.4)
    b.text(1.03, 1.0, "Phi-4 (primary)", transform=b.get_yaxis_transform(), fontsize=5.6, color=INK); b.text(1.68, 1.0, "Llama-3.1-8B", transform=b.get_yaxis_transform(), fontsize=5.6, color=INK); key(b, ["Phi-4", "Llama"], loc="lower center", anchor=(0.45, 1.0), ncol=2, line=True, styles=[STY[1], STY[2]]); f.text(0.005, 0.965, "(a)", fontsize=7); f.text(0.005, 0.495, "(b)", fontsize=7); save(f, "fig_s_marine")


def s_judged():
    raw = [r for r in table("judge.tex", "jResRows") if r]; names = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M9ev", "M7h"]; f, a = plt.subplots(figsize=(W, 0.72)); f.subplots_adjust(left=0.17, right=0.985, top=0.76, bottom=0.02)
    heat(a, [[r[0].replace("$^{\\ast}$", " (primary)").replace("$^\\ast$", " (primary)")] + r[1:] for r in raw], list(range(1, 12)), names, best=False); save(f, "fig_s_judged")


ALL = {f.__name__: f for f in (marine, pm, wg_systems, wg_contrasts, probe, sup_systems, sup_contrasts, s_ablation, s_templates, s_controls, s_marine, s_judged)}
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n](); plt.close("all"); print(n)
