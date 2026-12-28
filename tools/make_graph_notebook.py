"""Writes notebooks/MarineIR_graph_kaggle.ipynb: the witness-graph experiment (tools/graph_rag.py) on two T4 cards.

  python tools/make_graph_notebook.py [--test]
Without --test only the development topics (TREC-PM 2017-2019) are downloaded. The setup cell is the one of the main notebook.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); ap.add_argument("--marine", action="store_true", help="only the MarineIR questions"); a = ap.parse_args()
    main_nb = json.loads((ROOT / "notebooks" / "MarineIR_v2_kaggle.ipynb").read_text(encoding="utf-8"))
    setup = next("".join(c["source"]) for c in main_nb["cells"] if c["cell_type"] == "code" and "WORK = Path('/kaggle/working/INFORMATICA_MarineIR')" in "".join(c["source"]))
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "source": s.strip("\n"), "outputs": [], "execution_count": None})
    md("# MarineIR: witness-graph reranking\nLiterature knowledge graph (PubTator 3 + Disease Ontology), conjunctive graph search, graph-grounded LLM verification, fine-tuned cross-encoder and graph network on TREC Precision Medicine. "
       "Data use is fixed in the header of `tools/graph_rag.py`: topics 2017-2019 are development data, topics 2020 are the test set. Needs GPU T4 x2 and Internet. Attach `marineir-v2-code`; attach the output of an earlier version to reuse its stages.")
    code(f"TEST = {a.test}      # True once: the frozen configuration on the 2020 topics\nCHAIN_MODEL = 'Qwen/Qwen3-4B'\nRERANKER = 'Qwen/Qwen3-Reranker-4B'\nCE_MODEL = 'ncbi/MedCPT-Cross-Encoder'\nVARIANTS = ['none', 'graph', 'rewired']\nTARGET = 1000        # corpus_path() of the setup cell falls back to the frozen 498-article census")
    code(setup)
    if a.marine:
        code("""
sh('pip install -q rank_bm25 bitsandbytes 2>&1 | tail -1'); sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
import torch; N = max(1, torch.cuda.device_count())
def both(cmds):
    # one process per GPU
    ps = [subprocess.Popen(c, shell=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i % N), 'TOKENIZERS_PARALLELISM': 'false'}) for i, c in enumerate(cmds)]
    bad = [c for p, c in zip(ps, cmds) if p.wait()]
    if bad: raise RuntimeError(f'failed: {bad}')
""")
    else:
        code("""
import re
RUN = Path('/kaggle/working') / ('graph_rag_test' if TEST else 'graph_rag_dev'); RUN.mkdir(exist_ok=True)
for old in glob.glob(f'/kaggle/input/**/{RUN.name}/kg.json', recursive=True):      # stages finished by an earlier version
    want = re.search(r'KG_VERSION = (\\d+)', Path('tools/graph_rag.py').read_text()).group(1)
    if str(json.loads(Path(old).read_text()).get('kg_version')) != want: print('not reused (other graph version):', old); continue
    shutil.copytree(Path(old).parent, RUN, dirs_exist_ok=True); subprocess.run(['chmod', '-R', 'u+w', str(RUN)]); print('reused', old)
sh('pip install -q rank_bm25 lightgbm bitsandbytes 2>&1 | tail -1'); sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())
G = 'python tools/graph_rag.py'; N = max(1, torch.cuda.device_count())
def both(cmds):
    # one process per GPU
    ps = [subprocess.Popen(c, shell=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i % N), 'TOKENIZERS_PARALLELISM': 'false'}) for i, c in enumerate(cmds)]
    bad = [c for p, c in zip(ps, cmds) if p.wait()]
    if bad: raise RuntimeError(f'failed: {bad}')
def shards(cmd, stem):
    if len([p for p in RUN.glob(stem + '.*.json') if not p.stem.endswith('d')]) < N: both([f'{cmd} --shard {i} --shards {N}' for i in range(N)])
if not (RUN / 'kg.json').exists(): stage('graph', lambda: sh(f'{G} kg --out {RUN}' + (' --test' if TEST else '')))
DEV = ''
if TEST:                                                                          # scores of the development topics are taken over from the finished development run
    d = [Path(p).parent for p in glob.glob('/kaggle/input/**/graph_rag_dev/fuse.json.gz', recursive=True)]
    if len(d) != 1: raise SystemExit(f'the output of the development version must be attached once, found {d}')
    DEV = f' --dev {d[0]}'; print('development run', d[0], sorted(p.name for p in d[0].glob('*.json')))
if not (RUN / 'prepare.json').exists(): stage('prepare', lambda: sh(f'{G} prepare --run {RUN}' + DEV))
if FAILED: raise SystemExit('stopped before the GPU stages: ' + '; '.join(FAILED))
""")
        code("stage('rerank', lambda: shards(f'{G} rerank --run {RUN} --model {RERANKER}', 'rerank'))\nfor v in VARIANTS:\n    stage('chain ' + v, lambda: shards(f'{G} chain --run {RUN} --model {CHAIN_MODEL} --variant {v}', 'chain_' + v))\nif TEST: stage('probe', lambda: sh(f'{G} probe --run {RUN} --model {CHAIN_MODEL}'))")
        code("""
def ce():
    # all missing (variant, fold) pairs, longest list first on the freer card
    todo = [(v, f) for f in range(5) for v in ('text', 'text2', 'graph') if not (RUN / f'ce_{v}.{f}.json').exists()]
    halves = [[], []]
    for k, x in enumerate(todo): halves[k % 2].append(x)
    both([' && '.join(f'{G} ce --run {RUN} --variant {v} --model {CE_MODEL} --folds {f}' for v, f in h) for h in halves if h])
stage('cross-encoder', ce)
""")
        code("stage('fuse', lambda: sh(f'{G} fuse --run {RUN} --gnn'))\nshutil.rmtree(WORK / 'cache', ignore_errors=True)\nprint('ALL STAGES OK' if not FAILED else 'FAILED: ' + '; '.join(FAILED)); print(f'total {(time.time() - START) / 60:.0f} min')")
    if a.test or a.marine:                                          # MarineIR questions with the frozen condition checker (provisional LLM labels)
        code("""
MR = WORK / 'data/marine_graph'; MO = Path('/kaggle/working/graph_marine'); shutil.copytree(MR, MO, dirs_exist_ok=True); M = 'python tools/graph_marine.py'
def marine():
    for f in glob.glob('/kaggle/input/**/graph_marine/chain_*.json', recursive=True):      # verifier scores finished by an earlier version
        shutil.copy(f, MO); print('reused', f)
    for v in VARIANTS:
        if len(list(MO.glob(f'chain_{v}.*.json'))) < N: both([f'{M} chain --run {MR} --out {MO} --variant {v} --model {CHAIN_MODEL} --shard {i} --shards {N}' for i in range(N)])
    for judge, spec in (('phi', 'microsoft/phi-4@4bit#primed'), ('llama', 'NousResearch/Meta-Llama-3.1-8B-Instruct#primed')):
        sh(f'{M} pairs --run {MR} --out {MO} --labels {MR}/labels --judge {judge} --corpus "{corpus_path()}"')
        sh(f'python tools/llm_judge.py --pairs {MO}/judge_pairs.jsonl --model "{spec}" --batch 8')
        sh(f'{M} report --run {MR} --out {MO} --labels {MR}/labels "{latest("judge")}" --judge {judge}')
stage('marine', marine)
sh('pip list 2>/dev/null | grep -i "^torch \\|^transformers\\|^lightgbm"')
print('marine stage finished; failed stages:', FAILED)
""")
    nb = {"cells": cells, "metadata": {**main_nb["metadata"]}, "nbformat": 4, "nbformat_minor": 4}
    out = ROOT / "notebooks" / "MarineIR_graph_kaggle.ipynb"; out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8"); print(out, len(cells), "cells; TEST =", a.test)


if __name__ == "__main__":
    main()
