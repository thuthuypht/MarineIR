"""Small controlled event graph for titles. No use of qrels or the source workbook."""
import re,random
from functools import lru_cache
import numpy as np
types=['target catch order','bycatch order','bycatch group','intervention','comparison arm','fishing gear','FAO fishing area','mitigation mechanism']
def parse(q):
 parts=q.split('comparison with ',1)[1].rstrip('.').split(', ')
 return [(next(k for k in types if part.startswith(k+' ')),part) for part in parts]
def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))
def tok(s):return [t[:-1] if len(t)>4 and t.endswith('s') and not t.endswith('ss') else t for t in norm(s).split()]
def value(k,p):return norm(p[len(k):])
# Each group has typed child -> parent links. Swap permutes parent assignments within relation.
groups=[
{'hook and line':'longline|longlining|hook|long lining|long liner|longliner','gillnet':'gill net|driftnet','trawl':'trawler','trap':'pot'},
{'scombriformes':'tuna|mackerel|albacore','istiophoriformes':'swordfish|marlin|billfish','gadiformes':'cod|haddock|pollock','decapoda':'prawn|shrimp|lobster|crab','salmoniformes':'salmon|trout','pleuronectiformes':'halibut|flatfish','procellariiformes':'petrel|albatross|fulmar|shearwater','testudines':'turtle','artiodactyla':'whale|porpoise|dolphin','carcharhiniformes':'blue shark|sandbar shark|hammerhead','squaliformes':'dogfish','lamniformes':'mako|thresher','myliobatiformes':'stingray'},
{'seabird':'procellariiformes|gannet|gull|bird','cetacean':'artiodactyla','elasmobranch':'shark|ray|carcharhiniformes|squaliformes|lamniformes|myliobatiformes','pinniped':'seal|sea lion','turtle':'sea turtle'},
{'sensory':'pinger|acoustic alarm|illuminator|illumination|magnet|light','physical':'circle hook|grid|weighting|setting funnel|line shooter'},
{'67':'gulf of alaska|bering sea|washington coast','77':'california|hawaii','48':'south georgia','37':'mediterranean|black sea','21':'northwest atlantic','27':'north sea|baltic sea','41':'southwest atlantic','87':'southeast pacific','34':'eastern central atlantic'}]
alias={'gillnet':['gill net'],'hook and line':['hook line'],'toriline':['tori line','bird scaring line','streamer line'],'pinger':['acoustic alarm'],'setting funnel':['underwater setting funnel'],'illuminator':['illumination'],'line shooter':['line shooting'],'seabird':['sea bird'],'cetacean':['cetacea'],'elasmobranch':['elasmobranchs']}
import json
for k,v in json.load(open('terms.json')).items():
 alias[k]=sorted(set(alias.get(k,[]))|{norm(x) for x in v if norm(x) and norm(x)!=k})
def edges(swap):
 rng=random.Random(40);out={}
 for group in groups:
  keys=list(group);v=keys[:]
  if swap:
   while any(x==y for x,y in zip(keys,v)):rng.shuffle(v)
  for x,y in zip(keys,v):out[y]=group[x].split('|')
 return out
graphs={'Real':edges(False),'Swap':edges(True),'Alias':{}}
@lru_cache(None)
def paths(mode,x,depth=2):
 out=[(x,)]+[(x,a) for a in alias.get(x,[])]
 if depth:
  for c in graphs[mode].get(x,[]):
   for p in paths(mode,c,depth-1):
    if x not in p:out.append((x,)+p)
 return out
@lru_cache(None)
def evidence(q,title,mode):
 slots=parse(q);best=None
 for clause in re.split(r'[;]|\bwhereas\b',title.lower()):
  line=' '+' '.join(tok(clause))+' ';hits=[];signal=0.
  for k,part in slots:
   x=value(k,part);found=[]
   for path in paths(mode,x):
    needle=' '+' '.join(tok(path[-1]))+' '
    if needle in line:found.append((len(path),path,line.index(needle)))
   if not found:continue
   _,p,pos=min(found);hits.append((k,p))
   before=line[max(0,pos-45):pos];after=line[pos:pos+50]
   incidental=bool(re.search(r'bycatch|incidental|mortality|reduc|deterr',before+' '+after))
   target=bool(re.search('target',before) or re.search('fishery|longline|trawl',after))
   if k in types[:3]:signal+=(target-incidental) * (1 if k==types[0] else -1)
   if k in types[3:5]:signal+=(1 if k==types[3] else -1)*(-1 if re.search('control|versus|compared to',before) else 1)
  coverage=len(hits)/len(slots)
  full=int(len(hits)==len(slots))
  features=(coverage,full,signal/len(slots),sum(len(p)>1 for k,p in hits)/len(slots))
  if best is None or features>best[0]:best=(features,hits)
 return best
def graphscore(q,t,m):
 (c,f,r,_),hits=evidence(q,t,m)
 return .55*c+.35*f+.10*r
