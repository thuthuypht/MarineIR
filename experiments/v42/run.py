from inputs import inputs
from graph import *
from score import read,score,sha
import csv,hashlib,json,sys,itertools,math
from pathlib import Path
from collections import Counter
from scipy.optimize import minimize
from scipy.special import expit

def save(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def bm25(d,q):
 counts=[Counter(tok(x['title'])) for x in d]
 dl=np.array([sum(c.values()) for c in counts])
 def term(w):
  f=np.array([c[w] for c in counts]);df=sum(f>0)
  return np.log(1+(len(d)-df+.5)/(df+.5))*2.2*f/(f+1.2*(.25+.75*dl/dl.mean()))
 return np.stack([sum(term(w) for w in sorted({w for k,p in parse(x['query']) for w in tok(value(k,p))})) for x in q])
def scale(z):
 return (z-z.min(1,keepdims=True))/np.maximum(np.ptp(z,axis=1,keepdims=True),1e-8)
def semantic(folder,source):
 d,q,p,pairs=inputs(folder)
 rows=read(source)
 assert {r['input'] for r in rows}=={hashlib.sha256(json.dumps(pairs).encode()).hexdigest()}
 assert len({r['revision'] for r in rows})==1 and rows[0]['revision']
 a=np.array([float(v) for r in rows for v in r['scores'].split()])
 assert len(a)==len(pairs) and np.isfinite(a).all()
 n=len(d)*len(q)
 return a[:n].reshape(len(q),len(d)),a[n:].reshape(len(p),2),rows[0]['revision']
def role_features(d,p,logits,mode):
 title={x['docid']:x['title'] for x in d}
 def vector(s,t):
  features,hits=evidence(s,t,mode)
  return np.array([features[2],*[(int(any(k==key for k,path in hits))) for key in types[:5]]])
 raw=np.stack([vector(x['A'],title[x['docid']])-vector(x['B'],title[x['docid']]) for x in p])
 return np.column_stack([np.tanh(logits[:,0]-logits[:,1]),raw])
def fit(X,y,ids):
 # Pairwise log loss (two-option contrastive objective), equal mass per study.
 m=Counter(ids);w=np.array([1/m[i] for i in ids]);Z=X*y[:,None]
 def loss(a):
  z=Z@a
  return w@np.logaddexp(0,-z)+.5*a@a,a-Z.T@(w*expit(-z))
 r=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
 assert r.success,r.message
 return r.x
def contrast(X,p):
 ymap={x['pairid']:1 if x['answer']=='A' else -1 for x in read('development/role_key.csv')}
 ids=np.array([x['docid'] for x in p]);y=np.array([ymap[x['pairid']] for x in p]);out=np.zeros(len(p))
 for j in sorted(set(ids)):
  train=ids!=j;out[~train]=X[~train]@fit(X[train],y[train],ids[train])
 return out,fit(X,y,ids).tolist()
def order(a):return np.argsort(-a,axis=1,kind='stable')
def policy(base,g,c):
 w,threshold,protect=c
 result=order(base)[:,:10].copy();z=base+w*g
 for i,top in enumerate(result):
  rest=top[protect:].copy();pool=order(base[i:i+1])[0,10:50]
  pool=pool[g[i,pool]>=.5]
  if threshold is not None and len(pool):
   j=pool[np.argmax(z[i,pool])];k=np.argmin(z[i,rest])
   if z[i,j]>z[i,rest[k]]+threshold:rest[k]=j
  top[protect:]=rest[np.argsort(-z[i,rest],kind='stable')]
 return result
def tune(base,g,q,d):
 rel={x['qid']:set() for x in q}
 for x in read('development/qrels.csv'):rel[x['qid']].add(x['docid'])
 main={x['qid'] for x in read('development/strata.csv') if x['primary']=='1'}
 keep=np.array([x['qid'] in main for x in q])
 y=np.array([[int(z['docid'] in rel[x['qid']]) for z in d] for x in q])
 ref=order(base)[:,:10];gain=1/np.log2(np.arange(2,12))
 def nd(a):return np.take_along_axis(y,a,axis=1)@gain/np.cumsum(gain)[np.minimum(10,y.sum(1))-1]
 old=nd(ref);grid=[]
 for w,t,k in itertools.product([0,.05,.15,.3],[None,0,.1],[0,2]):
  if w==0 and (t!=None or k):continue
  top=policy(base,g,[w,t,k]);now=nd(top)
  lost=np.array([sum(y[i,j] for j in set(r)-set(top[i])) for i,r in enumerate(ref)])
  hit=np.take_along_axis(y,ref,axis=1).sum(1)
  row={'w':w,'threshold':t,'protect':k,'ok':True}
  for key,ix in [('main',keep),('all',np.ones(len(q),bool))]:
   harm=float(np.mean(now[ix]<old[ix]-1e-10));loss=float(lost[ix].sum()/max(hit[ix].sum(),1))
   row.update({key:float(now[ix].mean()),key+'_harm':harm,key+'_loss':loss})
   row['ok'] &= harm<=.2 and loss<=.05
  grid.append(row)
 save('grid.csv',grid)
 x=max((x for x in grid if x['ok']),key=lambda r:(r['main'],-r['main_loss'],-r['main_harm'],-r['w']))
 return [x['w'],x['threshold'],x['protect']]
def run(folder,source):
 dev=folder=='development'
 if not dev:
  assert folder=='holdout'
  lock=json.load(open('freeze.json'))
  assert all(sha(k)==v for k,v in lock.items())
  cfg=json.load(open('model.json'))
  assert all(sha(k)==v for k,v in cfg['weights_sha256'].items())
 d,q,p,_=inputs(folder);bm=scale(bm25(d,q))
 if source=='cpu':
  assert dev
  logits,roles,rev=bm,np.zeros((len(p),2)),'cpu-only'
 else:logits,roles,rev=semantic(folder,source)
 if not dev:assert cfg['revision']==rev
 sem=scale(logits);base=.5*bm+.5*sem
 if not dev and cfg.get("rank_only_bm25",False):base=bm
 delta=roles[:,0]-roles[:,1];models={'Text':(order(base)[:,:10],delta)}
 if dev and source!='cpu':models.update(BM25=(order(bm)[:,:10],delta*0),MedCPT=(order(sem)[:,:10],delta))
 graph={};fitted={}
 for mode in ['Real','Alias','Swap']:
  g=graph[mode]=np.array([[graphscore(x['query'],z['title'],mode) for z in d] for x in q])
  X=role_features(d,p,roles,mode)
  if dev:
   z,fitted[mode]=contrast(X,p)
   if mode=='Real':c=tune(base,g,q,d)
   v40=order(base+.2*g)[:,:10]
   models['v40'+mode]=(v40,X[:,1])
   models['v41'+mode]=(v40,z)
  else:
   c=cfg['policy'];z=X@np.array(cfg['head'][mode])
  models[mode]=(policy(base,g,c),z)
 if dev:
  assert np.array_equal(models['v40Real'][0],models['v41Real'][0])
  cfg=dict(seed=40,selection='Dev primary nDCG, both harm and loss caps, then smaller loss, harm and weight',revision=rev,policy=c,head=fitted,Text='BM25 and MedCPT, equal minmax blend',Alias='Flat dictionary',Real='Typed paths',Swap='Within-relation shuffled parent links',weights_sha256={f:sha(f) for f in ['inputs.py','run.py','terms.json','graph.py','med.py','med39.csv'] if Path(f).exists()})
  if source=='cpu':cfg.update(Text='BM25',weights_sha256={k:sha(k) for k in ['inputs.py','run.py','terms.json','graph.py']})
  Path('model.json').write_text(json.dumps(cfg,indent=2))
 for n,(r,z) in models.items():
  save(n+'_rank.csv',[dict(qid=q[i]['qid'],docid=d[j]['docid'],rank=k+1) for i,row in enumerate(r) for k,j in enumerate(row)])
  save(n+'_roles.csv',[dict(pairid=x['pairid'],answer='A' if v>1e-7 else 'B' if v< -1e-7 else 'tie') for x,v in zip(p,z)])
 if dev:
  res=score(folder,folder,list(models));Path('dev.json').write_text(json.dumps(res,indent=2))
  save('results.csv',[dict(arm=n,subset=s,**v[s],role=v['both'],target=v['target'],measure=v['measure']) for n,v in res.items() for s in ['primary','all']])
  save('paths.csv',[dict(qid=x['qid'],docid=y['docid'],score=graph['Real'][i,j],paths=json.dumps(evidence(x['query'],y['title'],'Real')[1])) for i,x in enumerate(q) for j,y in enumerate(d)])
  print('policy',c,'revision',rev)
  for n,v in res.items():print(n,round(v['primary']['ndcg10'],5),round(v['both'],5))
if __name__=='__main__':run(*sys.argv[1:])
