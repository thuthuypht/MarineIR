"""Paired cluster uncertainty and diagnostics. Never calls the official scorer."""
from score import read,validate
from pathlib import Path
import csv,sys,json,numpy as np,itertools
from collections import defaultdict
dev=sys.argv[1]=='dev'
folder,key,pre,out=('development','development','dev_out/','dryrun') if dev else ('holdout','key','','report')
if not dev:assert Path('FINAL.json').exists()
Path(out).mkdir(exist_ok=True)
def write(name,rows):
 with open(out+'/'+name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
names=['Text','Alias','Swap','Real']
runs={m:validate(folder,pre+m) for m in names}
rel=defaultdict(set)
for r in read(key+'/qrels.csv'):rel[r['qid']].add(r['docid'])
gain=1/np.log2(np.arange(2,12))
rankrows=[]
for x in read(key+'/strata.csv'):
 q=x['qid'];R=rel[q];row=dict(qid=q,family=x['family'],primary=int(x['primary']),positive=len(R))
 for m,(r,_) in runs.items():
  row[m]=sum(gain[i] for i,j in enumerate(r[q]) if j in R)/sum(gain[:len(R)])
  row[m+'_hits']=len(R&set(r[q]))
  row[m+'_lost']=len((set(runs['Text'][0][q])&R)-set(r[q]))
 rankrows.append(row)
write('query_metrics',rankrows)
roles=[]
for x in read(key+'/role_key.csv'):
 row={k:x[k] for k in ['pairid','docid','kind']}
 for m,(_,r) in runs.items():
  y=r[x['pairid']];row[m]=.5 if y=='tie' else float(y==x['answer'])
 roles.append(row)
write('role_metrics',roles)
def average_by_study(rows):
 groups=defaultdict(list)
 for r in rows:groups[r['docid']].append(r)
 return [dict(docid=k,**{m:float(np.mean([r[m] for r in v])) for m in names}) for k,v in sorted(groups.items())]
rng=np.random.default_rng(42)
summary=[];contrasts=[];omissions=[];family_rows=[]
def compare(rows,which,unit):
 clusters=sorted({r[unit] for r in rows})
 groups=[[r for r in rows if r[unit]==k] for k in clusters]
 count=np.array(list(map(len,groups)))
 idx=rng.integers(0,len(groups),size=(10000,len(groups)))
 for m in names[:-1]:
  d=np.array([r['Real']-r[m] for r in rows]);cs=np.array([sum(r['Real']-r[m] for r in g) for g in groups])
  ci=np.quantile(cs[idx].sum(1)/count[idx].sum(1),[.025,.975])
  prob=None
  if which=='primary':
   flips=np.array(list(itertools.product([-1.,1.],repeat=len(groups))))
   prob=float(np.mean(abs(flips@cs)>=abs(cs.sum())-1e-12))
   for k,c,n in zip(clusters,cs,count):
    omissions.append(dict(reference=m,removed=k,delta=(cs.sum()-c)/(len(rows)-n)))
  contrasts.append(dict(subset=which,reference=m,n=len(rows),clusters=len(groups),delta=d.mean(),low=ci[0],high=ci[1],wins=int((d>1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),losses=int((d< -1e-10).sum()),p=prob,holm=None))
def agg(rows,m):
 a=np.array([r[m] for r in rows]);b=np.array([r['Text'] for r in rows])
 lost=sum(r[m+'_lost'] for r in rows);hits=sum(r['Text_hits'] for r in rows)
 return dict(n=len(a),ndcg10=a.mean(),recall10=np.mean([r[m+'_hits']/r['positive'] for r in rows]),lost=lost,ref_positive=hits,harm_rate=np.mean(a<b-1e-10),loss_rate=lost/hits if hits else None)
for sub in ['primary','all']:
 rows=[r for r in rankrows if sub=='all' or r['primary']]
 compare(rows,sub,'family')
 for m in names:
  z=agg(rows,m)
  summary.append(dict(subset=sub,model=m,**z))
  for k in sorted({r['family'] for r in rows}):
   family_rows.append(dict(subset=sub,model=m,family=k,**agg([r for r in rows if r['family']==k],m)))
  if not dev:
   final=json.load(open('FINAL.json'))[m][sub]
   assert all(abs(v-final[k])<1e-10 for k,v in z.items())
mx=0.
for i,c in enumerate(sorted(contrasts[:3],key=lambda r:r['p'])):
 mx=max(mx,min(1.,(3-i)*c['p']));c['holm']=mx
role_results=[]
for k in ['both','target','measure']:
 raw=[r for r in roles if k=='both' or r['kind']==k]
 by=average_by_study(raw);compare(by,k,'docid')
 for m in names:
  a=np.mean([x[m] for x in by])
  role_results.append(dict(subset=k,arm=m,documents=len(by),pairs=len(raw),study_score=a,correct=sum(x[m]==1 for x in raw),ties=sum(x[m]==.5 for x in raw)))
  if not dev:assert abs(a-json.load(open('FINAL.json'))[m][k])<1e-10
write('rank_summary',summary);write('role_summary',role_results);write('contrasts',contrasts);write('omit_family',omissions);write('families',family_rows)
print('Verified',len(rankrows),'queries and',len(roles),'role pairs')
print('risk',all(r['harm_rate']<=.2 and r['loss_rate']<=.05 for r in summary if r['model']=='Real'))
print('ontology contrasts',all(c['low']>0 and c['holm']<.05 for c in contrasts[:3]))
