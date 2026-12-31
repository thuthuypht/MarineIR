import os
os.environ.update(USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1')
import torch,hashlib,json,csv,math
from transformers import AutoModelForSequenceClassification,AutoTokenizer
name='ncbi/MedCPT-Cross-Encoder'
torch.manual_seed(39)
assert torch.cuda.is_available()
from huggingface_hub import hf_hub_download
from pathlib import Path
rev=Path(hf_hub_download(repo_id=name,filename='config.json',revision=revision)).parent.name
assert len(rev)==40 and (revision is None or revision==rev),rev
model=AutoModelForSequenceClassification.from_pretrained(name,revision=rev).cuda().eval()
tok=AutoTokenizer.from_pretrained(name,revision=rev)
print('MODEL39',rev,torch.cuda.get_device_name(),len(pairs),flush=True)
scores=[]
with torch.inference_mode():
 for i in range(0,len(pairs),48):
  batch=tok(pairs[i:i+48],padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
  scores.extend(model(**batch).logits.flatten().cpu().tolist())
assert len(scores)==len(pairs) and all(map(math.isfinite,scores))
digest=hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
with open('med39.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['input','revision','scores'])
 for i in range(0,len(scores),100):w.writerow([digest,rev,' '.join(map(str,scores[i:i+100]))])
print('DONE39',digest,hashlib.sha256(open('med39.csv','rb').read().replace(b'\r',b'')).hexdigest(),flush=True)
