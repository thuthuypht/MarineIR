"""Run the frozen retrieval branch on caller-supplied titles and structured queries."""
import argparse
from pathlib import Path
import json
import numpy as np
from run import bm25, graphscore, order, policy, read, save, scale, sha


def rank(docs, queries):
    cfg = json.loads(Path('model.json').read_text())
    if sha('model.json') != json.loads(Path('freeze.json').read_text())['model.json']:
        raise ValueError('Model digest mismatch')
    if not cfg['rank_only_bm25'] or len(docs) < 10 or not queries:
        raise ValueError('Expected v42, at least ten titles and one query')
    base = scale(bm25(docs, queries))
    yield 'Text', order(base)[:, :10]
    for arm in ('Alias', 'Swap', 'Real'):
        graph = np.array([[graphscore(q['query'], d['title'], arm)
                           for d in docs] for q in queries])
        yield arm, policy(base, graph, cfg['policy'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('documents')
    parser.add_argument('queries')
    parser.add_argument('output')
    args = parser.parse_args()
    docs, queries = read(args.documents), read(args.queries)
    rows = [dict(model=m, qid=queries[i]['qid'], docid=docs[j]['docid'], rank=k)
            for m, ranks in rank(docs, queries) for i, row in enumerate(ranks)
            for k, j in enumerate(row, 1)]
    save(args.output, rows)
