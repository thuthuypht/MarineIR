"""From the directory containing development/ or holdout/. Python 3.10+."""
from pathlib import Path
import hashlib,json,sys,math,csv,statistics,collections
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 with open(p,'x') as f:json.dump(obj,f,indent=2)
def check(ok):
 if not ok:raise ValueError('Input incomplete, modified, or out of protocol')
def validate(folder,prefix):
 docs={r['docid'] for r in read(folder+'/documents.csv')}
 qs={r['qid'] for r in read(folder+'/queries.csv')}
 ps={r['pairid'] for r in read(folder+'/role_pairs.csv')}
 rank=collections.defaultdict(list)
 for r in read(prefix+'_rank.csv'):
  check(r['docid'] in docs and int(r['rank'])==1+len(rank[r['qid']]))
  rank[r['qid']].append(r['docid'])
 check(set(rank)==qs and all(len(x)==len(set(x))==10 for x in rank.values()))
 roles={}
 for r in read(prefix+'_roles.csv'):
  check(r['pairid'] not in roles and r['answer'] in ['A','B','tie'])
  roles[r['pairid']]=r['answer']
 check(set(roles)==ps)
 return rank,roles
def score(folder,key,names):
 runs={n:validate(folder,n) for n in names}
 rel=collections.defaultdict(set)
 for r in read(key+'/qrels.csv'):rel[r['qid']].add(r['docid'])
 primary=[r['qid'] for r in read(key+'/strata.csv') if r['primary']=='1']
 gain=[1/math.log2(i+2) for i in range(10)]
 def nd(q,top):return sum(w for d,w in zip(top,gain) if d in rel[q])/sum(gain[:len(rel[q])])
 output={}
 for n,(a,b) in runs.items():
  stats={}
  for label,qs in [('primary',primary),('all',list(rel))]:
   ref=runs['Text'][0]
   old=[set(ref[q])&rel[q] for q in qs]
   lost=sum(len(x-set(a[q])) for x,q in zip(old,qs))
   harm=sum(nd(q,a[q])+1e-10<nd(q,ref[q]) for q in qs)
   stats[label]=dict(n=len(qs),ndcg10=statistics.mean(nd(q,a[q]) for q in qs),recall10=statistics.mean(len(set(a[q])&rel[q])/len(rel[q]) for q in qs),lost=lost,ref_positive=sum(map(len,old)),harm_rate=harm/len(qs),loss_rate=lost/sum(map(len,old)) if any(old) else None)
  for kind in ['target','measure','both']:
   d=collections.defaultdict(list)
   for r in read(key+'/role_key.csv'):
    if kind in ['both',r['kind']]:
     v=b[r['pairid']];d[r['docid']].append(.5 if v=='tie' else float(v==r['answer']))
   stats[kind]=statistics.mean(map(statistics.mean,d.values()))
  output[n]=stats
 return output
if __name__=='__main__':
 cmd=sys.argv[1];names=['Text','Alias','Swap','Real']
 if cmd=='dev':
  print(json.dumps(score('development','development',sys.argv[2:] or ['Text']),indent=2))
 else:
  hashes=json.load(open('manifest.json'))
  for p,v in hashes.items():
   if cmd=='final' or (not p.startswith('key/') and (cmd!='freeze' or not p.startswith('holdout/'))):check(sha(p)==v)
  files=['manifest.json','model.json','pipeline.zip']
  if cmd=='freeze':
   config=json.load(open('model.json'))
   check(all(k in config for k in names+['seed','selection','weights_sha256']))
   check(not Path('FINAL.json').exists())
   write('freeze.json',{p:sha(p) for p in files})
  elif cmd in ['commit','final']:
   check(json.load(open('freeze.json'))=={p:sha(p) for p in files})
   for n in names:validate('holdout',n)
   preds={p:sha(p) for n in names for p in [n+'_rank.csv',n+'_roles.csv','freeze.json']}
   if cmd=='commit':write('commit.json',preds)
   else:
    check(json.load(open('commit.json'))==preds)
    check(not Path('FINAL.json').exists())
    write('FINAL.json',score('holdout','key',names))
  else:raise ValueError(cmd)
