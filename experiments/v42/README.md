# MarineIR v42 — frozen bycatch retrieval experiment

This extension to the original MarineIR release uses titles and comparison records derived from [Huang et al. (2024), Supplementary Data 1](https://doi.org/10.1038/s41893-024-01422-7). A positive link requires a single extraction row containing all requested values. Unmatched pairs score zero. These are metadata proxies. The study split does not constitute independent human relevance assessment.

## CPU usage

Run from this directory with Python 3.11 or later.

    python -m pip install -r requirements.txt
    python -m unittest -v test_release
    python retrieve.py documents.csv queries.csv rankings.csv

Supply UTF-8 CSV files with unique docid,title (at least ten rows) and qid,query. Quote fields containing commas. Preserve document order for ties. Example query text is “Find a comparison with FAO fishing area 67, fishing gear trawl.” The parser expects the literal phrase “comparison with ” followed by comma-space separated typed conditions. See graph.py for supported fields. Use a fresh output filename.

The CPU entry point uses the frozen ranking policy without labels or neural scores. Text uses BM25. Alias adds dictionary matches. Swap permutes parent assignments within groups once. Real uses the original typed links. At most one qualifying title from ranks 11–50 enters the top ten. For paired role discrimination only, Text uses MedCPT and the other arms use fitted heads.

## Audit scope

The protocol, model, freeze and prediction digests, original analysis scripts and aggregate reports document the completed evaluation. The archival run.py requires the original inputs, pipeline archive, manifest and neural scores. Its development mode overwrites model.json and is for a separate working copy only. inputs.py and med.py describe the neural stage. score.py and statistics42.py require study-level materials. The workbook, split inputs, evaluation key, neural outputs and individual predictions are excluded. The public tests exercise synthetic inputs and check published aggregates. They do not rerun the held-out evaluation.

Of 314 queries on 81 held-out studies, 142 represent distinct positive sets. Primary nDCG@10 was 0.3197 (Text), 0.3320 (Alias), 0.3266 (Swap) and 0.3530 (Real). Real lost 2 of 221 baseline positives and reduced nDCG for 13 of 142 queries. The intervention/comparator role result tied both graph controls. The test set is spent. Use new studies for future confirmation.
