"""Writes notebooks/MarineIR_condition_kaggle.ipynb: condition-level supervision (tools/condition_sup.py) on two T4 cards.

  python tools/make_sup_notebook.py            development: LoRA training on TREC-PM 2017-2019, evaluation on 2020
  python tools/make_sup_notebook.py --test     TREC Genomics 2005 with the adapters of the finished development version
The notebook lists its input datasets itself (metadata.kaggle.dataSources).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS, GRAPH18 = 25051013, 25329549               # dataset versions: marineir-corpus-498; marineir-graph-v18 (output of notebook version 18, see below)
# Kaggle mounts the newest output of a notebook whatever version is attached, so the output of version 18 (knowledge graph, candidates and
# text scores of the 151 TREC-PM topics) was saved as a dataset of its own.

COMMON = """
RUN = sorted({Path(p).parent for p in glob.glob('/kaggle/input/**/graph_rag_test/pairs.jsonl*', recursive=True)})
sh('pip uninstall -y -q torchao 2>&1 | tail -1; pip install -q peft rank_bm25 2>&1 | tail -1'); sh('nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo no GPU')
import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())
S = 'python tools/condition_sup.py'; N = max(1, torch.cuda.device_count())
def both(cmds):
    # one process per GPU
    ps = [subprocess.Popen(c, shell=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i % N), 'TOKENIZERS_PARALLELISM': 'false', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}) for i, c in enumerate(cmds)]
    bad = [c for p, c in zip(ps, cmds) if p.wait()]
    if bad: raise RuntimeError(f'failed: {bad}')
"""
DEV = """
OUT = Path('/kaggle/working/sup'); OUT.mkdir(exist_ok=True)
if len(RUN) != 1: raise SystemExit(f'attach the dataset marineir-graph-v18 once, found {RUN}')
RUN = RUN[0]
stage('data', lambda: sh(f'{S} data --run {RUN} --out {OUT}'))
if FAILED: raise SystemExit('no training data')
def train(): both([' && '.join(f'{S} train --run {RUN} --out {OUT} --arm {a} --facts {f} --model {MODEL}' for a, f in q) for q in QUEUES[:N]])
stage('train', train)
stage('report', lambda: sh(f'{S} devreport --run {RUN} --out {OUT}'))
shutil.rmtree(WORK / 'cache', ignore_errors=True); print('ALL STAGES OK' if not FAILED else 'FAILED: ' + '; '.join(FAILED)); print(f'total {(time.time() - START) / 60:.0f} min')
"""

FUSE_CPU = """
OLD = sorted({Path(p).parent for p in glob.glob('/kaggle/input/**/sup/adapter_*/adapter_config.json', recursive=True)}); OUT = Path('/kaggle/working/sup')
if len(RUN) != 1 or not OLD: raise SystemExit(f'inputs missing: {RUN} {OLD}')
shutil.copytree(OLD[0].parent, OUT, dirs_exist_ok=True); print('kept', sorted(p.name for p in OUT.iterdir()))        # the adapters stay in the newest output
stage('fuse', lambda: sh(f'{S} devfuse --run {RUN[0]} --out {OUT}'))
shutil.rmtree(WORK / 'cache', ignore_errors=True); print('ALL STAGES OK' if not FAILED else 'FAILED: ' + '; '.join(FAILED))
"""

POST_CPU = """
OLD = sorted(Path(p).parent for p in glob.glob('/kaggle/input/**/genomics/report.json', recursive=True)); GEN = Path('/kaggle/working/genomics')
if len(OLD) != 1: raise SystemExit(f'the output of the test is missing: {OLD}')
shutil.copytree(OLD[0], GEN, dirs_exist_ok=True); print('kept', sorted(p.name for p in GEN.iterdir()))
stage('posthoc', lambda: sh(f'python tools/genomics2005.py posthoc --out {GEN}'))
shutil.rmtree(WORK / 'cache', ignore_errors=True); print('ALL STAGES OK' if not FAILED else 'FAILED: ' + '; '.join(FAILED))
"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); ap.add_argument("--fuse", action="store_true", help="CPU: combinations on the development topics"); ap.add_argument("--posthoc", action="store_true", help="CPU: exploratory controls on the stored scores of the test"); ap.add_argument("--notebook", type=int, default=0, help="version of this notebook whose output is attached"); ap.add_argument("--code", type=int, default=25329710, help="dataset version id of marineir-v2-code"); ap.add_argument("--extra", type=int, nargs="*", default=[], help="further dataset version ids"); a = ap.parse_args()
    main_nb = json.loads((ROOT / "notebooks" / "MarineIR_v2_kaggle.ipynb").read_text(encoding="utf-8"))
    setup = next("".join(c["source"]) for c in main_nb["cells"] if c["cell_type"] == "code" and "WORK = Path('/kaggle/working/INFORMATICA_MarineIR')" in "".join(c["source"]))
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "source": s.strip("\n"), "outputs": [], "execution_count": None})
    md("# MarineIR: condition-level supervision\nA language model learns from human judgments of single conditions (TREC Precision Medicine 2017-2019) and is applied to new query types. Data use is fixed in the header of `tools/condition_sup.py`"
       + (" and `tools/genomics2005.py`" if a.test else "") + ". Needs GPU T4 x2 and Internet.")
    code("TARGET = 1000        # corpus_path() of the setup cell falls back to the frozen 498-article census\nMODEL = 'Qwen/Qwen3-4B'\nQUEUES = [[('cond', 1), ('overall', 0)], [('cond', 0), ('overall', 1)]]      # (arm, facts) per GPU")
    code(setup); code(COMMON)
    if a.test:
        code((ROOT / "tools" / "genomics_cell.txt").read_text(encoding="utf-8"))
    else:
        code(FUSE_CPU if a.fuse else POST_CPU if a.posthoc else DEV)
    meta = {**main_nb["metadata"], "kaggle": {"accelerator": "none" if a.fuse or a.posthoc else "nvidiaTeslaT4", "dataSources": [{"sourceType": "datasetVersion", "sourceId": i} for i in (CORPUS, a.code, GRAPH18, *a.extra)] + ([{"sourceType": "kernelVersion", "sourceId": a.notebook}] if a.notebook else []),
                                              "isInternetEnabled": True, "language": "python", "sourceType": "notebook", "isGpuEnabled": not (a.fuse or a.posthoc)}}
    out = ROOT / "notebooks" / "MarineIR_condition_kaggle.ipynb"; out.write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}, indent=1, ensure_ascii=False), encoding="utf-8"); print(out, len(cells), "cells; test =", a.test)


if __name__ == "__main__":
    main()
