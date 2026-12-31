from score import read
def inputs(folder):
 d=read(folder+'/documents.csv');q=read(folder+'/queries.csv');p=read(folder+'/role_pairs.csv')
 titles={x['docid']:x['title'] for x in d}
 pairs=[[x['query'],y['title']] for x in q for y in d]+[[x[k],titles[x['docid']]] for x in p for k in 'AB']
 return d,q,p,pairs
if __name__=='__main__':
 import json,sys
 from pathlib import Path
 folder=sys.argv[1];rev=None
 if folder!='development':
  assert folder=='holdout' and Path('freeze.json').exists()
  rev=read('med39.csv')[0]['revision']
 code='revision='+repr(rev)+'\npairs='+repr(inputs(folder)[3])+'\n'+Path('med.py').read_text()
 Path('MarineIR_v39_'+folder+'.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'}},cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))])))
