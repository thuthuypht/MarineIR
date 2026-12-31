# MarineIR: witness-graph reasoning for evidence-grounded literature retrieval

Code, data and annotations for the manuscript

> Pham Thi Thu Thuy. *Witness Graphs for Multi-Constraint Literature Retrieval: Ranking and Condition-Level Evidence.*
> Manuscript in preparation for *Informatica*.

[MarineIR v42](experiments/v42/) adds a frozen bycatch title retrieval experiment, CPU inference, tests and aggregate results. The study uses metadata-derived labels. The original release is described below.

MarineIR reranks scientific articles by whether a single event reported by the study (observation, rearing,
transfer, capture, intended capture, landing) satisfies every condition of a query, using a small ontology of taxa,
places, gears and holding systems with verified edges, and records the passage, the role assignments and the
ontology edges behind every adjustment. Its second part replaces the event by a *witness subgraph* of a literature
knowledge graph (PubTator 3 and the Disease Ontology) and uses it for conjunctive graph search, for verification by a
language model one condition at a time, and for learning from human relevance labels.

## Contents

| Path | What it holds |
|---|---|
| `src/` | ontology and rule-based event extractor (`semantics.py`), ranking systems M1–M9 and variants (`ranking.py`), pooling and evaluation (`evaluation.py`) |
| `tools/` | role classifiers, LLM baselines, classifier event index, judging workbooks, expert packages, packaging for Kaggle |
| `config/ontology.json` | the ontology (schema 2, with the provenance of each edge) |
| `data/corpora/pmc498_accd9e_cf6ccbb7/` | frozen corpus: all 498 eligible open-access PMC articles (checksum in `data/snapshots/pmc_census.json`), with `attribution.csv` |
| `data/corpora/pmc32_469e680c14/` | 32-article engineering probe corpus |
| `data/queries/` | 40 natural questions in 20 families written by two domain experts, with relevance descriptions (Vietnamese), family splits and the original forms |
| `annotations/roles/`, `annotations/roles_uniform/` | expert role labels (first sample and uniform sample), adjudication records, agreement reports |
| `annotations/practice/` | assessor calibration round (relevance grades on two engineering probes) |
| `annotations/pilot/`, `annotations/roles/kaggle_*.json` | results of the GPU runs on Kaggle used in the manuscript |
| `annotations/llmjudge/` | LLM relevance labels: judge configurations and their agreement with NIST and expert labels, evaluation summaries, median-of-three labels |
| `annotations/trec_pm/` | results of the TREC Precision Medicine test with human labels (Kaggle run 13) |
| `config/trec_pm_vocab.json` | disease names and subclasses (Disease Ontology, release 2026-12-22, CC0) and gene names for that test |
| `tools/graph_rag.py`, `annotations/graph_rag/` | witness-graph reranking on TREC Precision Medicine; header with the frozen test protocol; logged development and test results |
| `tools/condition_sup.py`, `tools/genomics2005.py`, `config/genomics2005.json` | verifier trained with the assessors' labels for single conditions; second frozen test on the TREC 2005 Genomics Track (protocol in the header) |
| `tools/graph_marine.py`, `data/marine_graph/` | the condition verifier on the 40 marine questions, with facts from the event index |
| `results/` | run directories (manifest, inputs, outputs and checksums of every run) |
| `notebooks/MarineIR_v2_kaggle.ipynb` | GPU stages of the event-based systems (Kaggle, two T4 cards) |
| `notebooks/MarineIR_graph_kaggle.ipynb` | GPU stages of the witness-graph experiments (built by `tools/make_graph_notebook.py`; `--test` or `--marine`) |
| `notebooks/MarineIR_condition_kaggle.ipynb` | GPU stages of the second frozen test (built by `tools/make_sup_notebook.py`; without `--test` it builds the training run) |
| `tests/` | regression and invariance tests |
| `evidence/` | scripts that recompute the numbers, tables and figures of the manuscript from `annotations/` and `results/` |
| `docs/` | user guide and run log (Vietnamese) |

## Quick start (CPU)

```bash
pip install -r requirements-cpu.txt
python run.py test                # regression, ontology and invariance tests
python run.py smoke               # end-to-end run on the bundled fixtures
python run.py starter --backend lexical
```

GPU stages (neural text scores, learned role classifiers, LLM baselines, classifier event index, judging
workbooks) run in `notebooks/MarineIR_v2_kaggle.ipynb`; attach this repository as a dataset (see
`tools/pack_kaggle.py`) and the frozen corpus as a second dataset.

## Reproducing the reported numbers

Each figure and table of the manuscript is generated from files in `annotations/` and `results/` by the scripts in
`evidence/` (run from the repository root):

```bash
python evidence/check.py                      # six logical checks (Supplementary Section S1)
python evidence/census_from_log.py evidence/kaggle_census_log.txt > evidence/census.tex
python evidence/roles_from_json.py            # role-annotation results
python evidence/partc_from_queries.py         # natural queries, parser coverage, assessor calibration
python evidence/llm_from_results.py           # LLM baselines and pre-judgment statistics
python evidence/make_figures.py               # figures on the method, the corpus and the extracted roles
python evidence/judge_from_log.py             # LLM-judge agreement and ranking results
python evidence/verify_judge_numbers.py       # checks those numbers against the run directories in results/
python evidence/pm_from_log.py                # TREC Precision Medicine 2017-2019
python evidence/graph_from_log.py             # witness-graph experiments, development and first frozen test
python evidence/sup_from_log.py               # training on single conditions, second frozen test, exploratory controls
python evidence/make_result_figures.py        # result figures of the article and the supplement (from evidence/*.tex)
```

Every run directory in `results/` has a `manifest.json` with the code version,
input checksums and parameters. Ranking runs on the natural questions: pilot run `20261225T175707Z_rank_torch_5b079b19`,
classifier index `20261225T200119Z_rank_frozen_d4b76811`, the run used for the relevance pool
`20261226T001547Z_rank_merged_109d9ccf` (LLM reranker scored by log-odds; pool of 1,255 pairs in
`annotations/20261226T001547Z_rank_merged_109d9ccf_k10_bg3`) and the strong-text-profile run
`20261226T062801Z_rank_torch_dfccbfee`. `results/20261225T182350Z_rank_llm_3a6186ca` stored rounded probabilities
(most were 0) and is superseded; it is kept for provenance only.

## LLM relevance labels and the TREC-COVID check (code 2.0.30 and later)

The pooled pairs are labelled by open-weight LLM judges (`tools/llm_judge.py`; prompts in each `results/*_judge_*/example_prompt_*.txt`).
Every judge configuration is first checked against human labels: NIST labels on TREC-COVID (BEIR version, via
`ir_datasets`; `tools/judge_external.py`, run `results/20261226T070500Z_external_ead2b9ac`, where BM25, BM25 + MiniLM
cross-encoder and BM25 + bge-reranker-v2-m3 reach nDCG@10 0.643, 0.729 and 0.790 with the NIST labels) and the
experts' calibration set (`tools/judge_practice.py`). The primary judge is the configuration with the highest
linear-weighted kappa against NIST (Phi-4, 4-bit, primed prompt; stage L3 of the notebook). `run.py evaluate --qrels`
evaluates a ranking run with any label set and `tools/eval_report.py` summarises the evaluations; the 26 evaluation
runs of 26 December 2026 hold the per-question results and those of the median-of-three check
(`tools/median_labels.py`). No expert has validated the labels of the marine
pool; the article states this as a limitation. These labels are provisional: they
are LLM output, reported as such in the manuscript.

## TREC Precision Medicine test with human labels (code 2.0.34)

`tools/trec_pm.py` applies the scoring rule (all conditions supported by one unit, with or without ontology subclasses) to
120 topics of TREC Precision Medicine 2017-2019; its header holds the protocol, fixed before any ranking result was seen.
The weight is chosen on 2017 and tested on 90 topics of 2018-2019. Topics and judgments are downloaded from NIST and abstracts from PubMed;
they are not redistributed here. Main text profile, nDCG@10 (95% interval over 44 diseases):

| Contrast | Difference |
|---|---|
| evidence term vs text reranker (M7-M3) | +0.049 [+0.024, +0.088] |
| subclass inference (M7-M6, primary) | +0.011 [-0.004, +0.036]; strong text profile +0.020 [+0.006, +0.043] |
| one sentence vs whole abstract (M6-M5) | -0.007 [-0.025, +0.012] |
| zero-shot LLM reranker vs evidence (M9-M7) | -0.015 [-0.065, +0.020] |

With Phi-4 labels instead of human labels, the gain of the LLM reranker over the text baseline appears four times larger
(+0.150 vs +0.036), so LLM labels should not be used alone to rank LLM-based systems.

```bash
python tools/trec_pm.py prepare --out results/trec_pm_pinned   # GPU, internet access
python tools/trec_pm.py analyse --run results/trec_pm_pinned
```

## Witness-graph reranking (code 2.2.0 and later)

`tools/graph_rag.py` was developed on the 120 topics of 2017-2019 (five-fold cross-validation over diseases). Its header holds
the protocol of the test on the 31 judged topics of TREC Precision Medicine 2020 (disease, gene and treatment); it was
committed here (`33191f5`) before the test files were downloaded, and the test was run once. nDCG@10, 95% interval over diseases:

| Contrast | Development | Frozen test | p (test) |
|---|---|---|---|
| graph evidence added to the best text combination (**primary**) | +0.013 [+0.002, +0.023] | +0.006 [-0.008, +0.024] | 0.476 |
| condition verifier vs Qwen3-Reranker-4B | +0.014 [-0.017, +0.057] | **+0.120 [+0.071, +0.168]** | 0.036 (Holm) |
| facts of the right paper vs facts of another paper | +0.052 [+0.021, +0.073] | **+0.090 [+0.041, +0.157]** | 0.036 (Holm) |
| facts vs no facts in the verifier | -0.003 [-0.034, +0.020] | +0.015 [-0.033, +0.066] | n.s. |
| conjunctive vs additive PageRank | +0.060 [+0.039, +0.091] | -0.013 [-0.040, +0.005] | n.s. |

The primary contrast is therefore **not** confirmed, and the advantage of conjunctive graph search did not recur. All logged
results are in `annotations/graph_rag/`. The corpus holds judged abstracts only, so absolute values cannot be compared with
those of the TREC participants. Kaggle version 18 ran the test; its last stage (marine questions) stopped on a file that
Kaggle had unpacked and was repeated alone in versions 19 and 20 with the same settings.

```bash
python tools/graph_rag.py kg --out graph_run            # topics, abstracts, PubTator 3 annotations (about 10 minutes)
python tools/graph_rag.py prepare --run graph_run --dev # graph, text scores, witness subgraphs (GPU)
```

The remaining steps (`rerank`, `chain`, `ce`, `fuse`) are listed in the header and in the notebook.

On the 40 marine questions (`tools/graph_marine.py`, provisional LLM labels) neither the verifier nor its event facts improved on
the text baseline (verifier with facts vs M3: -0.014 [-0.125, +0.095]; facts vs none: -0.020 [-0.136, +0.092]), and facts of
another paper were again harmful (+0.248 [+0.148, +0.355] for the right facts). `python tools/graph_marine.py gaps --run
data/marine_graph --labels data/marine_graph/labels` shows how often the event facts deny a condition of a paper that the judges
call relevant.

## Licences

- Code: MIT (`LICENSE`).
- Ontology, queries, expert annotations and derived results: CC BY 4.0 (`LICENSE-DATA.md`).
- Article texts in `data/corpora/`: the original licences of the articles (CC BY 4.0 for 490, CC0 for 8 of the 498),
  listed with authors and DOI in each `attribution.csv`. Text was extracted from the PMC JATS XML and split into
  section-labelled passages; no other changes were made.

## Citation

See `CITATION.cff`.

## Acknowledgment

This research was funded by Nha Trang University for Science and Technology under grant number TR2026-13-06.

## Second frozen test: TREC 2005 Genomics Track (code 2.4.0 and later)

`tools/condition_sup.py` trains the verifier (LoRA on Qwen3-4B) with the separate labels that the assessors of TREC Precision
Medicine 2017-2019 gave to disease, gene, focus and treatment; a comparison model sees only the overall label. The configuration
was chosen on the 2020 topics (about 80 systems compared, logs in `annotations/graph_rag/sup_dev_log.txt` and
`sup_fuse_log.txt`). The protocol is the header of `tools/genomics2005.py`; it was committed here (`ca27b54`) before the judgments
of the Genomics Track were downloaded, and the test was run once (Kaggle version 25). 39 of the 40 topics have a relevant abstract.
nDCG@10, 95% interval over 27 groups of topics:

| Contrast | Difference | p |
|---|---|---|
| trained verifier added to the text combination (**primary**) | **+0.024 [+0.003, +0.052]** | 0.036 |
| condition labels and facts vs one overall label, verifier alone | -0.021 [-0.068, +0.023] | n.s. (Holm) |
| graph facts in the trained verifier | -0.000 [-0.033, +0.039] | n.s. (Holm) |
| full system vs fine-tuned cross-encoder | +0.033 [-0.002, +0.079] | n.s. (Holm) |
| evidence rule added to the untrained cross-encoder (descriptive) | +0.063 [+0.032, +0.095] | 0.0006, unadjusted |

The primary contrast is confirmed, but not for the expected reason: condition labels and facts do not improve on one overall
label. Exploratory controls written after the test (`genomics2005.py posthoc`, `sup_posthoc_log.txt`) show that adding BM25 or the
untrained Qwen3-Reranker to the same text combination gains +0.020 and +0.019, so a good part of the gain may come from combining
different rankers.
