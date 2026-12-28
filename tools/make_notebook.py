"""Build notebooks/MarineIR_v2_kaggle.ipynb (no nbformat dependency)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# MarineIR v2 on Kaggle (GPU + Internet)

Event-level ontology reasoning for retrieval of marine and fisheries literature (INFORMATICA manuscript).

**Before running:** *Settings → Accelerator: GPU T4 ×2 (or P100)* and *Settings → Internet: On*.
Attach the dataset that contains `marineir-v2-code.zip` (Add Input → your dataset). Run the cells in order;
each stage can be switched on/off in the next cell. All outputs go to `/kaggle/working/INFORMATICA_MarineIR`, and the last
cell packs everything new into `/kaggle/working/marineir_outputs.zip` (download it and unzip into `D:\\INFORMATICA_MarineIR`).

| Stage | Needs | Approx. time |
|---|---|---|
| A. tests + ontology check | – | 1 min |
| B. WoRMS / Marine Regions sync | Internet | 3–5 min |
| C. Starter on 32 articles, M1–M8 on GPU, compare with v1 | GPU + Internet (model download) | 3–5 min |
| D. Collect 1,000 Europe PMC articles | Internet | 30–60 min |
| E. M1–M8 on 1,000 articles (8 engineering probes) + role sheet | GPU | 10–20 min |
| F. Strong text baseline (BGE-base + bge-reranker-v2-m3) | GPU | 15–30 min |
| G. Natural-query pilot (only if `natural.csv` is filled; attach `marineir-corpus-498`) + zero-shot LLM reranker M9 | GPU + Internet | 30–50 min |
| I. Guideline-prompted LLM role labelling (0-shot and k-shot), scored like H | GPU + Internet | 20–40 min |
| J. Event index from the rules-first BiomedBERT classifier (5-seed ensemble) → M6h–M8h on the pilot candidates | GPU + Internet | 60–90 min |
| K. Pre-judgment statistics and the blinded judging workbooks C3 (pool of every system at depth 10 + 3 background papers) | – | 2 min |
| H. Role classifier on expert gold: DeBERTa-v3-base, + design weights, BiomedBERT; × 5 seeds each; hybrids, ensembles, two-phase estimate | GPU + Internet | 120–160 min |
"""),
    code("""
# ---- Switches ----
# Defaults for the current step (run 12): stage L3 only - every judge configuration is first checked against human labels
# (TREC-COVID NIST sample of run 11, the 37 calibration pairs of the experts); the primary judge for MarineIR is the
# configuration with the highest weighted kappa against NIST, fixed by this rule before any MarineIR result is seen.
# Attach marineir-v2-code, marineir-corpus-498 and the output of run 11. (Run 10/11 text follows.)
# Defaults for run 10: stage L only - LLM relevance labels (two judges of other model families than
# the M9 reranker) for the pool of run 9 and for the pool of a strong text profile, the external check of the judges on
# TREC-COVID (NIST labels), evaluation with the LLM labels, the stratified sample for the expert check, the judges on
# the calibration set and the evaluation at the fixed default setting (L2). Attach
# marineir-v2-code, marineir-corpus-498 and the output of run 9 of this notebook (Add Input -> Notebook output).
RUN_SYNC      = False   # B: WoRMS / Marine Regions lookup (ontology unchanged unless SYNC_WRITE)
SYNC_WRITE    = False   # B: write AphiaIDs and mark confirmed edges 'verified' (review the report first!)
RUN_STARTER   = False   # C
RUN_COLLECT   = False   # D
TARGET        = 1000    # D
RUN_RANK_1000 = False   # E
RUN_STRONG    = False   # F: robustness check with a stronger text baseline (BGE-base + bge-reranker-v2-m3)
RUN_PILOT     = False   # G (needs expert queries in data/queries/natural.csv and the dataset marineir-corpus-498)
RUN_LLM_RERANK = False  # G: zero-shot LLM reranker M9 / M9ev on the pilot run (tools/llm_rerank.py)
RUN_LLM_ROLES = False   # I: guideline-prompted LLM role labelling (tools/llm_roles.py)
LLM_MODEL     = 'Qwen/Qwen2.5-7B-Instruct'   # G, I: float16 over two T4 cards; falls back to Qwen2.5-3B-Instruct
LLM_SHOTS     = [0, 8]  # I: zero-shot and 8-shot (examples from train articles)
RUN_HYBRID_INDEX = False  # J: classifier event index -> M6h, M7h, M8h (needs a pilot run: from G, or shipped as dataset)
HYBRID_SEEDS  = [13, 21, 42, 77, 2026]   # J: BiomedBERT seeds of the ensemble that labels every corpus unit
RUN_MERGE_HYBRID = False  # J2: no new index; merge the rank_frozen run of an earlier version into the new LLM run
RUN_LLM_HYBRID = False  # I2: rules first, then the LLM role labels (role_llm runs from stage I or run 5), CPU
RUN_JUDGING   = False   # K: pilot statistics + C3 judging workbooks from the latest merged / LLM / pilot run
RUN_LLM_JUDGE = False   # L: LLM relevance labels + evaluation + external check + expert validation sample
JUDGE_MODELS  = ['NousResearch/Meta-Llama-3.1-8B-Instruct,unsloth/Meta-Llama-3.1-8B-Instruct',   # L: primary judge (fallback)
                 'ibm-granite/granite-3.3-8b-instruct,microsoft/Phi-3.5-mini-instruct']           # L: second judge (fallback)
V9_RUN        = '20261226T001547Z_rank_merged_109d9ccf'   # L: the run judged in run 9 (else G2 + J2 are recomputed)
L_STRONG      = True    # L: rank the natural queries with the strong text profile (BGE-base + bge-reranker-v2-m3) too
L_EXTERNAL    = True    # L: TREC-COVID check of the judges (ir_datasets beir/trec-covid; BM25, MiniLM CE, bge-reranker-v2-m3)
RUN_L2        = False   # L2: judges on the assessor calibration set + evaluation at the fixed default lambda/mu
L2_FIXED      = (0.25, 1.0)   # L2: lambda, mu of the probes (sensitivity to the selection on the training families)
RUN_L3        = False   # L3: judge configurations checked against human labels (TREC-COVID NIST, calibration set) -> MarineIR labels
JUDGE_CANDIDATES = [      # L3: (spec, label the MarineIR pools?); '#primed' starts the answer with "Grade:", '@4bit' loads in 4 bit
    ('NousResearch/Meta-Llama-3.1-8B-Instruct', False),        # configuration of run 11 (its MarineIR labels are reused)
    ('NousResearch/Meta-Llama-3.1-8B-Instruct#primed', True),
    ('ibm-granite/granite-3.3-8b-instruct', False),            # configuration of run 11
    ('ibm-granite/granite-3.3-8b-instruct#primed', True),
    ('microsoft/phi-4@4bit#primed,microsoft/Phi-3.5-mini-instruct#primed', True),
]
RUN_PM        = True    # M: TREC Precision Medicine 2017-2019 with NIST human labels (tools/trec_pm.py; protocol in its docstring)
RUN_ROLES     = False   # H: role classifier (done in run 4)
ROLE_SHEET_WITH_GOLD = 'annotations/roles/role_annotation_gold.csv'   # H: expert gold (shipped with the code); None = silver plumbing test
ROLE_SEEDS    = [13, 21, 42, 77, 2026]   # H: one DeBERTa run per seed; the summary reports mean, SD and a bootstrap vs the rules
ROLE_VARIANTS = {                          # H: one entry per encoder / training variant (flags for tools/train_roles.py)
    'text':   '',                                                   # DeBERTa-v3-base, typed entity markers
    'design': ' --design-weights annotations/roles/role_sampling.json',   # + inverse-sampling-fraction weights
    'biomed': ' --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',   # PubMed/PMC encoder
}
ROLE_COMBINE  = True    # H: rules-first hybrids and seed ensembles of each variant (tools/role_combine.py, CPU)
BATCH = 64
"""),
    code("""
import glob, os, shutil, subprocess, sys, zipfile, json, time
from pathlib import Path
WORK = Path('/kaggle/working/INFORMATICA_MarineIR')
# Always install the code of the attached dataset; results/, cache/, data/ and annotations/
# from an earlier session in the same notebook are kept (copy with dirs_exist_ok merges them).
NEW = Path('/kaggle/working/_marineir_code')
if NEW.exists(): shutil.rmtree(NEW)
NEW.mkdir()
zips = glob.glob('/kaggle/input/**/marineir-v2-code*.zip', recursive=True)
# code from datasets only (an attached notebook output also holds a run.py, of an older version): newest VERSION wins
def _ver(p):
    v = Path(p).parent / 'VERSION'
    return tuple(int(x) for x in v.read_text().strip().split('.')) if v.exists() else (0,)
runs = sorted((p for p in glob.glob('/kaggle/input/**/run.py', recursive=True)
               if '/results/' not in p and '/kaggle/input/notebooks/' not in p), key=_ver)[::-1]
zips = [z for z in zips if '/kaggle/input/notebooks/' not in z]
if zips:
    with zipfile.ZipFile(sorted(zips)[-1]) as z: z.extractall(NEW)
    SRC = NEW / 'INFORMATICA_MarineIR'
elif runs:
    SRC = NEW / 'INFORMATICA_MarineIR'
    shutil.copytree(Path(runs[0]).parent, SRC)
else:
    raise SystemExit('Attach the dataset with marineir-v2-code.zip first.')
subprocess.run(['chmod', '-R', 'u+w', str(SRC)])          # files under /kaggle/input are read-only
shipped = {p.name for p in (SRC / 'results').glob('*')}   # runs that come with the code
shutil.copytree(SRC, WORK, dirs_exist_ok=True)
shutil.rmtree(NEW)
for d in ('cache', 'results', 'annotations', 'data/snapshots'):
    (WORK / d).mkdir(parents=True, exist_ok=True)
# Frozen 498-article corpus (dataset marineir-corpus-498: documents.jsonl.gz, or parts documents.jsonl.gz.part*).
# With it, stage G ranks exactly the census corpus whose checksum is in data/snapshots/pmc_census.json.
import gzip, hashlib
snap = WORK / 'data/snapshots/pmc_census.json'
parts = sorted(glob.glob('/kaggle/input/**/documents.jsonl.gz.part*', recursive=True)) or \
        sorted(glob.glob('/kaggle/input/**/documents.jsonl.gz', recursive=True))
if snap.exists() and parts:
    rec = json.loads(snap.read_text())
    dest = WORK / 'data/corpora' / rec['dataset'] / 'documents.jsonl'
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = b''.join(Path(p).read_bytes() for p in parts)
    dest.write_bytes(gzip.decompress(raw))
    ok = hashlib.sha256(dest.read_bytes()).hexdigest() == rec['sha256']
    print('Frozen corpus:', dest, 'checksum OK' if ok else 'CHECKSUM MISMATCH')
    if not ok: raise SystemExit('Frozen corpus does not match data/snapshots/pmc_census.json')
# Ranking runs of an earlier version of this notebook (Add Input -> Notebook output): marineir_outputs.zip.
for oz in glob.glob('/kaggle/input/**/marineir_outputs.zip', recursive=True):
    with zipfile.ZipFile(oz) as z:
        names = [n for n in z.namelist() if n.startswith('results/') and ('_rank_' in n.split('/')[1] or '_role_llm_' in n.split('/')[1])]
        for n in names:
            if not (WORK / n).exists():
                z.extract(n, WORK)
        print('runs from', oz, ':', sorted({n.split('/')[1] for n in names}))
# Ranking runs shipped as a dataset (e.g. marineir-run5 with results/<ts>_rank_llm_<id>/): copied into results/.
# LLM-judge and external-check runs of an earlier version (notebook output) are copied the same way.
for mf in (glob.glob('/kaggle/input/**/results/*_rank_*/manifest.json', recursive=True)
           + glob.glob('/kaggle/input/**/results/*_judge_*/judge.json', recursive=True)
           + glob.glob('/kaggle/input/**/results/*_external_*/prepare.json', recursive=True)
           + glob.glob('/kaggle/input/**/results/*_practice_*/practice.json', recursive=True)):
    src_run = Path(mf).parent
    if not (WORK / 'results' / src_run.name).exists():
        shutil.copytree(src_run, WORK / 'results' / src_run.name)
        print('shipped run:', src_run.name)
print('Code version:', (WORK / 'VERSION').read_text().strip() if (WORK / 'VERSION').exists() else 'unknown')
os.chdir(WORK)
START = time.time()
def sh(cmd):
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True)
    if r.returncode: raise RuntimeError(f'failed: {cmd}')
FAILED = []
def stage(name, fn):
    # Run one stage; a failure is recorded and the notebook continues (outputs are always packaged).
    t0 = time.time()
    try:
        fn()
        print(f'--- stage {name} done in {(time.time() - t0) / 60:.1f} min', flush=True)
    except Exception as err:
        FAILED.append(f'{name}: {err}')
        print(f'!!! stage {name} FAILED: {err}  -> continuing; outputs will still be packaged', flush=True)
def corpus_path():
    # the frozen TARGET corpus, else the frozen census (all eligible articles when fewer than TARGET exist)
    for snap in (WORK / f'data/snapshots/pmc_target_{TARGET}.json', WORK / 'data/snapshots/pmc_census.json'):
        if snap.exists():
            return WORK / 'data/corpora' / json.load(open(snap))['dataset'] / 'documents.jsonl'
    return None
def best_corpus(min_docs=100):
    # the frozen TARGET corpus, else the largest partial corpus collected here (>= min_docs), else None
    if corpus_path() is not None:
        return corpus_path()
    sizes = [(sum(1 for _ in open(d / 'documents.jsonl')), d / 'documents.jsonl') for d in (WORK / 'data/corpora').glob('pmc*')
             if (d / 'documents.jsonl').exists() and (d / 'collection.json').exists()]
    sizes = [x for x in sizes if x[0] >= min_docs]
    if not sizes:
        return None
    n, f = max(sizes)
    print(f'WARNING: no {TARGET}-article snapshot; using the partial corpus {f.parent.name} ({n} articles)')
    return f
def latest(kind):
    # run folders are <stamp>_<kind>_<8 hex>; the exact pattern keeps 'role_sheet' from matching 'role_sheet_uniform'
    # ties within one second (short runs) are broken by the modification time of the folder
    runs = sorted((p for p in (WORK / 'results').glob(f'*_{kind}_' + '?' * 8) if not p.name.startswith('.')),
                  key=lambda p: (p.name.split('_')[0], p.stat().st_mtime))
    return runs[-1] if runs else None
import torch, transformers
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', '| torch', torch.__version__, '| transformers', transformers.__version__)
"""),
    md("## A. Regression tests and ontology structure"),
    code("""
def stage_a():
    sh('python run.py test')
    sh('python run.py ontology-check | tail -n 3')
stage('A tests', stage_a)
"""),
    md("## B. WoRMS / Marine Regions sync (Internet)\nWrites `config/ontology_lock.json` and `results/*_ontology_sync_*/ontology_sync.tsv`. Review mismatches before `SYNC_WRITE=True`."),
    code("""
if RUN_SYNC:
    stage('B ontology-sync', lambda: sh('python run.py ontology-sync' + (' --write' if SYNC_WRITE else '')))
"""),
    md("## C. Starter on the 32 bundled articles: M1–M8 with GPU text scores, compared with the v1 run"),
    code("""
def stage_c():
    sh(f'python run.py starter --backend torch --batch {BATCH}')
    gpu = latest('rank_torch')
    v1 = WORK / 'results/20261206T064850Z_rank_neural_e5938462'
    sh(f'python run.py compare --old "{v1}" --new "{gpu}"')
    # Agreement of GPU (FP32 PyTorch) and CPU (ONNX INT8) text scores on the same pairs.
    import numpy as np
    load = lambda p: {(r['qid'], r['id']): r['base'] for r in map(json.loads, open(p / 'features.jsonl'))}
    a, b = load(v1), load(gpu)
    keys = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    from scipy.stats import spearmanr
    print('pairs', len(keys), '| Spearman(ONNX INT8, torch FP32) =', round(spearmanr(x, y).correlation, 4), '| max |diff| =', round(float(abs(x - y).max()), 4))
    print(json.load(open(gpu / 'manifest.json'))['invariance_checks'])
if RUN_STARTER:
    stage('C starter', stage_c)
"""),
    md("## D. Collect the 1,000-article corpus (Internet)\nWith `--census`, if fewer than TARGET eligible articles exist (candidate pool exhausted), the whole eligible set is frozen as `data/snapshots/pmc_census.json` and used by E–G. Europe PMC first; if its search service is down (HTTP 5xx after ~2 min of retries) the collector switches to NCBI: PubMed `[tiab]` search (same title/abstract conditions) → PMC full text, plus a licence-filtered PMC search for completeness (union, deduplicated), in a seeded random order, with PubMed-abstract and PMC-licence prefilters; `collection.json` records `source_used` and `accepted_by_route`. If fewer than 1,000 eligible articles exist, stage E still runs on the partial corpus (printed as a WARNING). Resumable: XML is cached in `cache/xml`. Check `collection.json` and `excluded.tsv`."),
    code("""
def stage_d():
    try:
        sh(f'python run.py collect --target {TARGET} --census')
    finally:                     # report the collection even when it fell short of TARGET
        c = best_corpus(1)
        if c is not None:
            col = json.load(open(c.parent / 'collection.json'))
            docs = [json.loads(l) for l in open(c)]
            from collections import Counter
            print('years', dict(sorted(Counter(d.get('year', '') for d in docs).items())),
                  '| licences', dict(Counter('CC0' if 'publicdomain' in (d.get('license') or '') else 'CC BY' for d in docs)),
                  '| top DOI prefixes (publishers)', Counter(d.get('doi', '').split('/')[0] for d in docs).most_common(8))
            print(c, '\\n', json.dumps({k: col.get(k) for k in ('count', 'source_used', 'by_stratum', 'exclusion_reasons',
                  'candidates_considered', 'considered_by_route', 'full_texts_downloaded', 'rejected_before_download', 'accepted_by_route', 'pool_exhausted', 'ncbi_licence_filter', 'created_utc', 'protocol_sha256')}, indent=1))
if RUN_COLLECT:
    stage('D collect', stage_d)
"""),
    md("## E. M1–M8 on the 1,000-article corpus with the 8 engineering probes, plus a role-annotation sheet"),
    code("""
def stage_e():
    CORPUS = best_corpus()
    if CORPUS is None:
        raise RuntimeError('no collected corpus with >= 100 articles (stage D did not finish)')
    sh(f'python run.py rank --corpus "{CORPUS}" --queries examples/engineering.tsv --backend torch --batch {BATCH}')
    R1000 = latest('rank_torch')
    m = json.load(open(R1000 / 'manifest.json'))
    print({k: m[k] for k in ('document_count', 'event_count', 'proof_count', 'invariance_checks', 'systems_available')})
    print(json.dumps(json.load(open(R1000 / 'extraction.json')), indent=1))
    sh(f'python run.py annotate-roles --run "{R1000}" --articles 60 --per-article 10')
    sh(f'python run.py summarize --run "{R1000}"')           # numbers for the manuscript, printed to the log
    sh(f'python run.py report --run "{R1000}" && cat "{R1000}/tables.tex" "{R1000}/summary.tex"')
if RUN_RANK_1000:
    stage('E rank 1000', stage_e)
"""),
    md("## F. Robustness: a stronger text baseline (optional)"),
    code("""
def stage_f():
    sh(f'python run.py rank --corpus "{best_corpus() or "data/corpora/pmc32_469e680c14/documents.jsonl"}" --queries examples/engineering.tsv --backend torch --profile strong --batch 32')
    sh(f'python run.py summarize --run "{latest("rank_torch")}"')
if RUN_STRONG:
    stage('F strong baseline', stage_f)
"""),
    md("## G. Natural-query pilot (only after experts have written `data/queries/natural.csv`)\nRanks the 40 expert queries on the frozen 498-article corpus (attach the dataset `marineir-corpus-498`) with all systems M1–M8, then (with `RUN_LLM_RERANK`) adds the zero-shot LLM reranker M9 and M9ev = M9 + event term on the same top-100 candidates (`results/*_rank_llm_*`). The judging workbooks are built afterwards from the downloaded LLM run with `tools/judging.py build`, so the pool also contains the top 10 of M9 and M9ev."),
    code("""
def stage_g():
    sh(f'python run.py pilot --target {TARGET} --backend torch --batch {BATCH} --depth 10')
    run = latest('rank_torch')
    q = sum(1 for _ in open(run / 'queries.jsonl'))
    print('pilot run:', run.name, '| queries:', q)
    if q != 40: raise RuntimeError(f'expected 40 natural queries, got {q}')
    if RUN_LLM_RERANK:
        sh(f'python tools/llm_rerank.py --run "{run}" --model {LLM_MODEL} --batch 4')
def stage_g2():                    # LLM reranker alone, on the pilot run of an earlier version (notebook output)
    run = latest('rank_torch')
    print('pilot run:', run.name)
    sh(f'python tools/llm_rerank.py --run "{run}" --model {LLM_MODEL} --batch 4')
if RUN_PILOT:
    stage('G pilot', stage_g)
elif RUN_LLM_RERANK:
    stage('G2 LLM reranker', stage_g2)
"""),
    md("## I. LLM role-labelling baseline\nThe same test units (and the uniform sample) as stage H are labelled by the LLM given the annotators' guideline; `role_summary.py` and `role_population.py` score it exactly like the trained classifiers, and `role_results.py` writes `/kaggle/working/role_results.json`."),
    code("""
def stage_i():
    sheet = ROLE_SHEET_WITH_GOLD
    uniform = latest('role_sheet_uniform')
    ugold = WORK / 'annotations/roles_uniform/role_annotation_gold.csv'
    for k in LLM_SHOTS:
        try:
            ex = f' --extra-sheet "{uniform / "role_annotation.csv"}"' if uniform else ''
            sh(f'python tools/llm_roles.py --sheet "{sheet}"{ex} --shots {k} --model {LLM_MODEL} --batch 4')
            run = latest('role_llm')
            sh(f'python tools/role_summary.py --sheet "{sheet}" --name llm{k}shot --runs "{run}"')
            if uniform and ugold.exists():
                sh(f'python tools/role_population.py --base-gold "{sheet}" --uniform-gold "{ugold}" '
                   f'--uniform-meta "{uniform / "role_sheet.json"}" --name llm{k}shot --runs "{run}"')
        except Exception as err:
            FAILED.append(f'I llm {k}-shot: {err}')
            print(f'!!! LLM {k}-shot FAILED: {err}', flush=True)
    sh('python tools/role_results.py')
    shutil.copy(latest('role_results') / 'role_results.json', '/kaggle/working/role_results.json')
if RUN_LLM_ROLES:
    stage('I LLM roles', stage_i)
def stage_i2():
    sheet = ROLE_SHEET_WITH_GOLD
    uniform = latest('role_sheet_uniform')
    ugold = WORK / 'annotations/roles_uniform/role_annotation_gold.csv'
    runs = sorted(p for p in (WORK / 'results').glob('*_role_llm_' + '?' * 8))
    if not runs: raise RuntimeError('no role_llm run')
    for run in runs:
        tag = json.load(open(run / 'metrics.json'))['seed']
        ex = f' --extra-sheet "{uniform / "role_annotation.csv"}"' if uniform else ''
        sh(f'python tools/role_combine.py --sheet "{sheet}"{ex} --name {tag} --runs "{run}"')
        hyb = [str(p) for p in sorted((latest('role_combined') / 'hybrid').glob('seed*'))]
        quoted = ' '.join(f'"{r}"' for r in hyb)
        sh(f'python tools/role_summary.py --sheet "{sheet}" --name {tag}+hybrid --runs {quoted}')
        sh(f'python tools/role_population.py --base-gold "{sheet}" --uniform-gold "{ugold}" '
           f'--uniform-meta "{uniform / "role_sheet.json"}" --name {tag}+hybrid --runs {quoted}')
    sh('python tools/role_results.py')
    shutil.copy(latest('role_results') / 'role_results.json', '/kaggle/working/role_results_llm_hybrid.json')
if RUN_LLM_HYBRID:
    stage('I2 LLM rules-first hybrid', stage_i2)
"""),
    md("## J. Event index from the rules-first classifier\nEvery ontology mention in a Methods/Results sentence of the corpus is labelled by a five-seed BiomedBERT ensemble trained on the expert gold (rules first, threshold on dev); `tools/hybrid_events.py` adds the classifier's roles to the rule events, `run.py rank --events ... --base-from <pilot run>` recomputes the event features with the same candidates and text scores, and `tools/merge_events_variant.py` adds them to the pilot (or LLM) run as M6h, M7h and M8h."),
    code("""
def stage_j():
    base = latest('rank_llm') or latest('rank_torch')
    if base is None: raise RuntimeError('no pilot run: run stage G or attach the dataset with the shipped run')
    sh(f'python tools/corpus_units.py --run "{base}"')
    units = latest('role_units') / 'role_annotation.csv'
    sheet = ROLE_SHEET_WITH_GOLD
    runs = []
    for seed in HYBRID_SEEDS:
        sh(f'python tools/train_roles.py --sheet "{sheet}" --model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext '
           f'--seed {seed} --extra-sheet "{units}"')
        runs.append(str(latest('role_classifier')))
    quoted = ' '.join(f'"{r}"' for r in runs)
    sh(f'python tools/role_combine.py --sheet "{sheet}" --extra-sheet "{units}" --name biomedindex --runs {quoted}')
    comb = latest('role_combined')
    sh(f'python tools/hybrid_events.py --run "{base}" --units "{units}" --pred "{comb / "hybrid_ensemble" / "all" / "predictions_extra.csv"}"')
    ev = latest('events_hybrid') / 'events.jsonl'
    sh(f'python run.py rank --corpus "{corpus_path()}" --queries data/queries/natural.csv --events "{ev}" --base-from "{base}"')
    sh(f'python tools/merge_events_variant.py --into "{base}" --from "{latest("rank_frozen")}"')
def stage_j2():                    # reuse the classifier index of an earlier version (its rank_frozen run)
    base, frozen = latest('rank_llm'), latest('rank_frozen')
    print('merge', frozen.name, 'into', base.name)
    sh(f'python tools/merge_events_variant.py --into "{base}" --from "{frozen}"')
if RUN_HYBRID_INDEX:
    stage('J hybrid event index', stage_j)
elif RUN_MERGE_HYBRID:
    stage('J2 merge classifier index', stage_j2)
"""),
    md("## K. Pre-judgment statistics and judging workbooks\nPrints witness coverage, top-10 overlaps and the questions on which M7 and M6 differ (`tools/pilot_stats.py`), then builds the blinded workbooks `C3_ChamDiem_ChuyenGia1.xlsx` and `C3_ChamDiem_ChuyenGia2.xlsx` from the pool of every system (`tools/judging.py build`); they are also zipped as `/kaggle/working/C3_ChamDiem.zip`, and `/kaggle/working/MarineIR_PhanC3.zip` is the complete package for the coordinator (one folder per expert, guide with the calibration agenda and the letter)."),
    code("""
def stage_k():
    run = latest('rank_merged') or latest('rank_llm') or latest('rank_torch')
    print('judging run:', run.name)
    out = WORK / 'C3'
    sh(f'python tools/judging.py build --run "{run}" --depth 10 --background 3 --out "{out}"')
    pool = WORK / 'annotations' / f'{run.name}_k10_bg3'
    sh(f'python tools/pilot_stats.py --run "{run}" --pool "{pool}"')
    shutil.copy(latest('pilot_stats') / 'pilot_stats.json', '/kaggle/working/pilot_stats.json')
    with zipfile.ZipFile('/kaggle/working/C3_ChamDiem.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob('*.xlsx')):
            z.write(f, f.name)
        z.write(pool / 'pool.json', 'pool.json')
    # complete package for the coordinator: workbooks per expert + guide, calibration agenda and letter
    sh(f'python tools/c3_package.py --pool "{pool}" --workbooks "{out}" --out /kaggle/working/MarineIR_PhanC3')
    print(open('/kaggle/working/pilot_stats.json').read())
if RUN_JUDGING:
    stage('K judging workbooks', stage_k)
"""),
    md("## L. LLM relevance labels, external check and evaluation\nTwo instruction-tuned judges from model families other than the M9 reranker (Llama-3.1-8B-Instruct, Granite-3.3-8B-Instruct) grade every pooled pair 0/1/2 from the question, its relevance description (English), the assessment rules, title, abstract and excerpts (`tools/llm_judge.py`); consensus = argmax of the mean probabilities. The same judges grade a stratified sample of NIST-labelled TREC-COVID pairs and the top 10 of BM25, BM25 + MiniLM cross-encoder and BM25 + bge-reranker-v2-m3 (`tools/judge_external.py`), which gives their agreement with human labels and a comparison of the pipeline with published BEIR results. `run.py evaluate --qrels` evaluates the run of run 9 and a strong-text-profile run with each label set; `tools/eval_report.py` prints the test results and the eligible-subset analysis; `tools/validation_sample.py` draws the 180 pairs for the expert check (`/kaggle/working/C3b_KiemChung.zip`). RESULT lines: JUDGE, EXTERNAL, EVAL."),
    code("""
def stage_l():
    sh('pip install -q ir_datasets rank_bm25 2>&1 | tail -1')
    base = WORK / 'results' / V9_RUN
    if not base.exists():
        print('run of run 9 not attached: recomputing the LLM reranker (G2) and the merge (J2)')
        stage_g2(); stage_j2()
        base = latest('rank_merged')
    print('main run:', base.name)
    sh(f'python run.py pool --run "{base}" --depth 10 --background 3')
    pools = [WORK / 'annotations' / f'{base.name}_k10_bg3']
    print('main pool pairs:', sum(1 for _ in open(pools[0] / 'pool_ids.tsv')) - 1)
    evals = [(base, pools[0], 'main')]
    if L_STRONG:
        try:
            sh(f'python run.py rank --corpus "{corpus_path()}" --queries data/queries/natural.csv --backend torch --profile strong --batch 32')
            strong = latest('rank_torch')
            sh(f'python run.py pool --run "{strong}" --depth 10 --background 3')
            pools.append(WORK / 'annotations' / f'{strong.name}_k10_bg3')
            evals.append((strong, pools[1], 'strong'))
        except Exception as err:
            FAILED.append(f'L strong profile: {err}'); print('!!! strong profile FAILED:', err, flush=True)
    ext = None
    if L_EXTERNAL:
        try:
            sh('python tools/judge_external.py prepare --dataset beir/trec-covid --per-grade 6 --depth 100')
            ext = latest('external')
        except Exception as err:
            FAILED.append(f'L external prepare: {err}'); print('!!! external prepare FAILED:', err, flush=True)
    models = ' '.join(f'--model "{m}"' for m in JUDGE_MODELS)
    sh('python tools/llm_judge.py ' + ' '.join(f'--pool "{p}"' for p in pools) + f' {models} --batch 8')
    judge = latest('judge')
    jmeta = json.load(open(judge / 'judge.json'))
    reports = []
    for run, pool, name in evals:
        for m, info in jmeta['models'].items():
            label = f"{name}:{m.split('/')[-1]}"
            try:
                sh(f'python run.py evaluate --run "{run}" --pool "{pool}" --qrels "{judge / info["file"]}"')
                reports.append((latest('evaluation'), label))
            except Exception as err:
                FAILED.append(f'L evaluate {label}: {err}'); print('!!! evaluate FAILED:', label, err, flush=True)
    if reports:
        sh('python tools/eval_report.py ' + ' '.join(f'--evaluation "{e}" --label "{l}"' for e, l in reports))
    if ext is not None:
        try:
            sh(f'python tools/llm_judge.py --pairs "{ext / "pairs.jsonl"}" --domain "biomedicine (COVID-19)" --generic-rules {models} --batch 8')
            sh(f'python tools/judge_external.py score --ext "{ext}" --judge "{latest("judge")}"')
        except Exception as err:
            FAILED.append(f'L external judge: {err}'); print('!!! external judge FAILED:', err, flush=True)
    cons = judge / 'qrels_consensus.tsv'
    out = Path('/kaggle/working/C3b_KiemChung')
    sh(f'python tools/validation_sample.py --pool "{pools[0]}" --qrels "{cons if cons.exists() else judge / jmeta["models"][next(iter(jmeta["models"]))]["file"]}" --out "{out}"')
    with zipfile.ZipFile('/kaggle/working/C3b_KiemChung.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob('*')):
            z.write(f, f.name)
    summary = {'judge': jmeta, 'reports': [json.load(open(e / 'report.json')) for e, _ in reports if (e / 'report.json').exists()],
               'external': json.load(open(ext / 'summary.json')) if ext is not None and (ext / 'summary.json').exists() else None,
               'external_prepare': json.load(open(ext / 'prepare.json')) if ext is not None and (ext / 'prepare.json').exists() else None}
    json.dump(summary, open('/kaggle/working/judge_results.json', 'w'), indent=1, default=str)
    print('summary: /kaggle/working/judge_results.json')
if RUN_LLM_JUDGE:
    stage('L LLM judges + evaluation', stage_l)
"""),
    md("## L2. Judges on the calibration set; evaluation at fixed lambda and mu\nThe judges grade the 37 pairs that both experts graded in the calibration round (`tools/judge_practice.py`), and every main and strong run is evaluated again with each label set at the fixed setting `L2_FIXED` (the default of the probes) instead of the setting selected on the training families. Uses the judge run of stage L (this session or an attached output)."),
    code("""
def stage_l2():
    sh('python tools/judge_practice.py prepare')
    prac = latest('practice')
    models = ' '.join(f'--model "{m}"' for m in JUDGE_MODELS)
    sh(f'python tools/llm_judge.py --pairs "{prac / "pairs.jsonl"}" {models} --batch 8')
    sh(f'python tools/judge_practice.py score --practice "{prac}" --judge "{latest("judge")}"')
    # the marine judge run: the newest judge run whose pools are pools of rank runs
    judges = sorted(p for p in (WORK / 'results').glob('*_judge_' + '?' * 8) if json.load(open(p / 'judge.json')).get('pools'))
    if not judges: raise RuntimeError('no judge run of the pools (stage L)')
    judge = judges[-1]; jmeta = json.load(open(judge / 'judge.json'))
    fixed = WORK / 'annotations' / 'fixed_setting.json'
    json.dump({'selected_weight': L2_FIXED[0], 'selected_mu': L2_FIXED[1]}, open(fixed, 'w'))
    reports = []
    for pname in jmeta['pools']:
        pool = WORK / 'annotations' / pname
        if not pool.exists():
            sh(f'python run.py pool --run "{WORK / "results" / pname.rsplit("_k10_bg3", 1)[0]}" --depth 10 --background 3')
        run = WORK / 'results' / json.load(open(pool / 'pool.json'))['run']
        name = 'strong' if '_rank_torch_' in run.name else 'main'
        for m, info in jmeta['models'].items():
            label = f"{name}-fixed:{m.split('/')[-1]}"
            try:
                sh(f'python run.py evaluate --run "{run}" --pool "{pool}" --qrels "{judge / info["file"]}" --calibration "{fixed}"')
                reports.append((latest('evaluation'), label))
            except Exception as err:
                FAILED.append(f'L2 evaluate {label}: {err}'); print('!!! evaluate FAILED:', label, err, flush=True)
    if reports:
        sh('python tools/eval_report.py ' + ' '.join(f'--evaluation "{e}" --label "{l}"' for e, l in reports))
    summary = {'practice': json.load(open(prac / 'summary.json')),
               'fixed_reports': [json.load(open(e / 'report.json')) for e, _ in reports if (e / 'report.json').exists()]}
    json.dump(summary, open('/kaggle/working/judge_results_l2.json', 'w'), indent=1, default=str)
    print('summary: /kaggle/working/judge_results_l2.json')
if RUN_L2:
    stage('L2 calibration-set judges + fixed setting', stage_l2)
"""),
    md("## L3. Judge configurations checked against human labels\nEach configuration in `JUDGE_CANDIDATES` grades the TREC-COVID pairs of run 11 (agreement with the NIST labels) and the 37 calibration pairs of the experts; the configurations marked True also grade the MarineIR pools. The **primary judge is the configuration with the highest linear-weighted kappa against NIST on the stratified sample**, a rule fixed before any MarineIR result is computed; the others are reported as sensitivity analyses. Each label set is evaluated on the main and strong runs at the selected and at the fixed setting; the run-11 labels are evaluated too. Writes `/kaggle/working/judge_results_l3.json` and `/kaggle/working/C3b_KiemChung.zip` (expert sample from the primary labels)."),
    code("""
def stage_l3():
    sh('pip install -q bitsandbytes 2>&1 | tail -1')
    ext = latest('external')
    if ext is None:
        sh('python tools/judge_external.py prepare --dataset beir/trec-covid --per-grade 6 --depth 100'); ext = latest('external')
    prac = latest('practice')
    if prac is None:
        sh('python tools/judge_practice.py prepare'); prac = latest('practice')
    base = WORK / 'results' / V9_RUN
    stro = [p for p in sorted((WORK / 'results').glob('*_rank_torch_' + '?' * 8))
            if json.load(open(p / 'manifest.json')).get('profile') == 'strong']
    runs = [(base, 'main')] + ([(stro[-1], 'strong')] if stro else [])
    pools = {}
    for run, name in runs:
        sh(f'python run.py pool --run "{run}" --depth 10 --background 3')
        pools[name] = WORK / 'annotations' / f'{run.name}_k10_bg3'
    print('pools:', {k: v.name for k, v in pools.items()}, flush=True)
    fixed = WORK / 'annotations' / 'fixed_setting.json'
    json.dump({'selected_weight': L2_FIXED[0], 'selected_mu': L2_FIXED[1]}, open(fixed, 'w'))
    reports = []
    def evaluate_all(judge, prefix):
        jm = json.load(open(judge / 'judge.json'))
        for m, info in jm['models'].items():
            for run, name in runs:
                for fx in (False, True):
                    label = f"{prefix}{name}{'-fixed' if fx else ''}:{m.split('/')[-1]}"
                    try:
                        sh(f'python run.py evaluate --run "{run}" --pool "{pools[name]}" --qrels "{judge / info["file"]}"'
                           + (f' --calibration "{fixed}"' if fx else ''))
                        reports.append((latest('evaluation'), label))
                    except Exception as err:
                        FAILED.append(f'L3 evaluate {label}: {err}'); print('!!! evaluate FAILED:', label, err, flush=True)
    # labels of run 11 (unprimed judges and their consensus), evaluated with the corrected report
    r11 = sorted(p for p in (WORK / 'results').glob('*_judge_' + '?' * 8) if json.load(open(p / 'judge.json')).get('pools'))
    if r11:
        evaluate_all(r11[-1], 'r11-')
    hub = Path.home() / '.cache' / 'huggingface' / 'hub'
    cands = {}
    models = ' '
    for idx, (spec, marine) in enumerate(JUDGE_CANDIDATES):
        rec = {'marine': marine}
        try:
            sh(f'python tools/llm_judge.py --pairs "{ext / "pairs.jsonl"}" --domain "biomedicine (COVID-19)" --generic-rules --model "{spec}" --keep-cache --batch 8')
            jx = latest('judge'); used = next(iter(json.load(open(jx / 'judge.json'))['models']))
            sh(f'python tools/judge_external.py score --ext "{ext}" --judge "{jx}"')
            rec.update(used=used, external=json.load(open(jx / 'external_summary.json'))['judges'][used], external_run=jx.name)
            sh(f'python tools/llm_judge.py --pairs "{prac / "pairs.jsonl"}" --model "{used}" --keep-cache --batch 8')
            jp = latest('judge')
            sh(f'python tools/judge_practice.py score --practice "{prac}" --judge "{jp}"')
            rec.update(practice=json.load(open(jp / 'practice_summary.json'))['judges'][used], practice_run=jp.name)
            if marine:
                sh('python tools/llm_judge.py ' + ' '.join(f'--pool "{p}"' for p in pools.values()) + f' --model "{used}" --keep-cache --batch 8')
                rec['marine_run'] = latest('judge').name
        except Exception as err:
            FAILED.append(f'L3 candidate {spec}: {err}'); print('!!! candidate FAILED:', spec, err, flush=True)
        cands[spec] = rec
        keep = {s.split('#')[0].split('@')[0] for c, _ in JUDGE_CANDIDATES[idx + 1:] for s in c.split(',')}
        for d in hub.glob('models--*'):
            if d.name[len('models--'):].replace('--', '/', 1) not in keep:
                shutil.rmtree(d, ignore_errors=True)
    ok = {s: r for s, r in cands.items() if r['marine'] and r.get('marine_run') and r.get('external')}
    if not ok: raise RuntimeError('no judge configuration labelled the MarineIR pools')
    primary = max(ok, key=lambda s: ok[s]['external']['stratified_sample']['kappa_linear'] or -1)
    print('PRIMARY judge (highest weighted kappa vs NIST):', ok[primary]['used'],
          {s: r['external']['stratified_sample']['kappa_linear'] for s, r in ok.items()}, flush=True)
    for s, r in ok.items():
        evaluate_all(WORK / 'results' / r['marine_run'], 'P-' if s == primary else '')
    if reports:
        sh('python tools/eval_report.py ' + ' '.join(f'--evaluation "{e}" --label "{l}"' for e, l in reports))
    pj = WORK / 'results' / ok[primary]['marine_run']
    pf = json.load(open(pj / 'judge.json'))['models'][ok[primary]['used']]['file']
    out = Path('/kaggle/working/C3b_KiemChung')
    sh(f'python tools/validation_sample.py --pool "{pools["main"]}" --qrels "{pj / pf}" --out "{out}"')
    with zipfile.ZipFile('/kaggle/working/C3b_KiemChung.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob('*')):
            z.write(f, f.name)
    summary = {'rule': 'primary = highest linear-weighted kappa against NIST on the stratified TREC-COVID sample',
               'primary': primary, 'candidates': cands, 'external_prepare': json.load(open(ext / 'prepare.json')),
               'judges': {r['marine_run']: json.load(open(WORK / 'results' / r['marine_run'] / 'judge.json')) for r in ok.values()},
               'r11_judge': json.load(open(r11[-1] / 'judge.json')) if r11 else None,
               'reports': [json.load(open(e / 'report.json')) for e, _ in reports if (e / 'report.json').exists()]}
    json.dump(summary, open('/kaggle/working/judge_results_l3.json', 'w'), indent=1, default=str)
    print('summary: /kaggle/working/judge_results_l3.json')
if RUN_L3:
    stage('L3 judge selection + MarineIR labels', stage_l3)
"""),
    md("## M. TREC Precision Medicine with human labels\nThe scoring rule of M5-M7 and the LLM reranker M9 on 120 public topics (disease + gene) with NIST-organised judgments; the protocol is fixed in the docstring of `tools/trec_pm.py`. RESULT lines start with PM and PMJUDGE."),
    code("""
def stage_m():
    sh('pip install -q rank_bm25 bitsandbytes 2>&1 | tail -1')
    base = WORK / 'results' / 'trec_pm_pinned'; strong = WORK / 'results' / 'trec_pm_strong'
    cache = '/kaggle/working/trec_pm_pubmed.jsonl.gz'
    sh(f'python tools/trec_pm.py prepare --out "{base}" --profile pinned --cache {cache}')
    sh(f'python tools/trec_pm.py analyse --run "{base}"')
    def strong_run():
        sh(f'python tools/trec_pm.py prepare --out "{strong}" --profile strong --cache {cache}')
        sh(f'python tools/trec_pm.py analyse --run "{strong}"')
    stage('M strong text profile', strong_run)
    sh(f'python tools/trec_pm.py llm --run "{base}" --batch 8')
    sh(f'python tools/trec_pm.py analyse --run "{base}"')
    sh(f'python tools/trec_pm.py pairs --run "{base}"')
    sh(f'python tools/llm_judge.py --pairs "{base / "pairs.jsonl"}" --domain "precision medicine" --generic-rules --model "microsoft/phi-4@4bit#primed" --model "NousResearch/Meta-Llama-3.1-8B-Instruct#primed" --batch 8')
    sh(f'python tools/trec_pm.py judges --run "{base}" --judge "{latest("judge")}"')
if RUN_PM:
    stage('M TREC-PM', stage_m)
"""),
    md("## H. Role classifier\nWith `ROLE_SHEET_WITH_GOLD` set (default: the expert gold shipped with the code), DeBERTa-v3-base is trained once per seed in `ROLE_SEEDS` on the train articles, the threshold is chosen on dev, and `tools/role_summary.py` reports test micro F1 (mean ± SD over seeds) against the rules with an article-level bootstrap, for every entry of `ROLE_VARIANTS` (DeBERTa-v3-base with typed entity markers; the same with design weights; BiomedBERT), plus rules-first hybrids and seed ensembles (`ROLE_COMBINE`); `tools/role_population.py` gives the two-phase estimate over all candidate sentences of the test articles, and `tools/role_results.py` prints one `RESULT` line per system and writes `/kaggle/working/role_results.json`. With `None`, `--silver` only checks the plumbing (**never report those numbers**)."),
    code("""
def stage_h():
    if not ROLE_SHEET_WITH_GOLD and latest('role_sheet') is None:   # no 1,000-article sheet: use the starter run
        sh(f'python run.py annotate-roles --run "{latest("rank_torch")}" --articles 30 --per-article 10')
    sheet = ROLE_SHEET_WITH_GOLD or str(latest('role_sheet') / 'role_annotation.csv')
    if not ROLE_SHEET_WITH_GOLD:
        sh(f'python tools/train_roles.py --sheet "{sheet}" --model microsoft/deberta-v3-base --silver --epochs 1')
        return
    if not Path(sheet).exists():
        raise RuntimeError(f'gold sheet not found: {sheet}')
    print(open(Path(sheet).parent / 'gold_status.json').read() if (Path(sheet).parent / 'gold_status.json').exists() else '')
    uniform = latest('role_sheet_uniform')    # unbiased supplementary sample of held-out sentences (labelled later)
    extra = f' --extra-sheet "{uniform / "role_annotation.csv"}"' if uniform else ''
    ugold = WORK / 'annotations/roles_uniform/role_annotation_gold.csv'
    def score(name, runs):
        quoted = ' '.join(f'"{r}"' for r in runs)
        sh(f'python tools/role_summary.py --sheet "{sheet}" --name {name} --runs {quoted}')
        if uniform and ugold.exists():   # design-based (two-phase) estimate on all candidate sentences of the test articles
            sh(f'python tools/role_population.py --base-gold "{sheet}" --uniform-gold "{ugold}" '
               f'--uniform-meta "{uniform / "role_sheet.json"}" --name {name} --runs {quoted}')
    for variant, flags in ROLE_VARIANTS.items():
        try:
            runs = []
            for seed in ROLE_SEEDS:
                sh(f'python tools/train_roles.py --sheet "{sheet}" --model microsoft/deberta-v3-base --seed {seed}{flags}{extra}')
                runs.append(str(latest('role_classifier')))
            quoted = ' '.join(f'"{r}"' for r in runs)
            sh(f'python tools/collect_predictions.py --name {variant} --runs {quoted}')
            score(variant, runs)
            if ROLE_COMBINE:
                dw = ' --design-weights annotations/roles/role_sampling.json' if 'design-weights' in flags else ''
                ex = f' --extra-sheet "{uniform / "role_annotation.csv"}"' if uniform else ''
                sh(f'python tools/role_combine.py --sheet "{sheet}"{ex} --name {variant}{dw} --runs {quoted}')
                comb = latest('role_combined')
                score(f'{variant}+hybrid', sorted(str(p) for p in (comb / 'hybrid').glob('seed*')))
                score(f'{variant}+ensemble', [str(comb / 'ensemble' / 'all')])
                score(f'{variant}+hybrid_ensemble', [str(comb / 'hybrid_ensemble' / 'all')])
        except Exception as err:          # one failing variant (e.g. a model download) does not stop the others
            FAILED.append(f'H variant {variant}: {err}')
            print(f'!!! variant {variant} FAILED: {err}', flush=True)
    sh('python tools/role_results.py')
    shutil.copy(latest('role_results') / 'role_results.json', '/kaggle/working/role_results.json')
    sh(f'python run.py score-roles --sheet "{sheet}" --split all')
if RUN_ROLES:
    stage('H role classifier', stage_h)
"""),
    md("## Package outputs\nDownload `marineir_outputs.zip` from the Output panel and unzip into `D:\\\\INFORMATICA_MarineIR` (it only contains new runs, the new corpus, the ontology lock file and annotation sheets)."),
    code("""
new_runs = [p for p in (WORK / 'results').glob('*') if p.name not in shipped and not p.name.startswith('.')]
out = Path('/kaggle/working/marineir_outputs.zip')
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for run in new_runs:
        for f in run.rglob('*'):
            z.write(f, f.relative_to(WORK))
    for extra in ['config/ontology_lock.json', 'config/ontology.json', 'data/snapshots', 'annotations']:
        p = WORK / extra
        for f in ([p] if p.is_file() else p.rglob('*') if p.exists() else []):
            if f.is_file(): z.write(f, f.relative_to(WORK))
    census = json.load(open(WORK / 'data/snapshots/pmc_census.json'))['dataset'] if (WORK / 'data/snapshots/pmc_census.json').exists() else None
    for c in (WORK / 'data/corpora').glob('pmc*'):
        if c.name not in ('pmc32_469e680c14', census):   # the frozen census corpus is already on your disk
            for f in c.rglob('*'): z.write(f, f.relative_to(WORK))
summary = {'code_version': (WORK / 'VERSION').read_text().strip() if (WORK / 'VERSION').exists() else None,
           'failed_stages': FAILED, 'runs': sorted(p.name for p in new_runs), 'minutes': round((time.time() - START) / 60, 1)}
for run in new_runs:
    for name in ('manifest.json', 'extraction.json', 'summary.json', 'compare.json'):
        if (run / name).exists():
            d = json.load(open(run / name))
            summary[run.name + '/' + name] = {k: d[k] for k in d if k not in ('code', 'models', 'platform', 'mismatches')}
json.dump(summary, open('/kaggle/working/kaggle_summary.json', 'w'), indent=1, default=str)
print(out, round(out.stat().st_size / 1e6, 1), 'MB  | summary: /kaggle/working/kaggle_summary.json')
print('ALL STAGES OK' if not FAILED else 'STAGES THAT FAILED (see messages above):\\n  ' + '\\n  '.join(FAILED))
"""),
]


def build():
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "MarineIR_v2_kaggle.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Notebook:", out)


if __name__ == "__main__":
    build()
