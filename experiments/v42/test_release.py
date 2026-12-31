import unittest
import numpy as np
from retrieve import rank, read, policy, graphscore


class Release(unittest.TestCase):
    def test_graph(self):
        q = 'Find a comparison with FAO fishing area 67, fishing gear trawl.'
        title = 'Trawl fisheries in the Bering Sea'
        self.assertGreater(graphscore(q, title, 'Real'), graphscore(q, title, 'Alias'))
        docs = [dict(title=title)] + [dict(title='other study')] * 11
        outputs = dict(rank(docs, [dict(query=q)]))
        self.assertEqual(set(outputs), {'Text','Real','Alias','Swap'})
        self.assertEqual(outputs['Real'][0, 0], 0)

    def test_admission(self):
        b = np.linspace(1, 0, 51)[None, :]
        g = np.zeros_like(b)
        g[0, 10] = .49
        self.assertEqual(policy(b, g, [.3,0,0]).tolist(), [list(range(10))])
        g[0, 10:12] = .9
        result = set(policy(b, g, [.3,0,0])[0])
        self.assertEqual(result, set(range(9)) | {10})

    def test_table(self):
        rows = read('report/rank_summary.csv')
        self.assertEqual(len(rows), 8)
        for r in rows:
            if r['model'] == 'Real':
                self.assertEqual(round(float(r['ndcg10']),4),
                                 .3530 if r['subset']=='primary' else .3167)
                self.assertLessEqual(float(r['loss_rate']), .05)
                self.assertLessEqual(float(r['harm_rate']), .2)
