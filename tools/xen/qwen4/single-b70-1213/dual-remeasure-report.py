from pathlib import Path
from statistics import median
import json,math
root=Path(__file__).parent
versions=['v1.10.27','v1.10.28']
sessions={versions[0]:[1,4],versions[1]:[2,3]}
cases=['json64k','code','prose']
data={}
report=[]
for case in cases:
 for ver in versions:
  rows=[]
  for session in sessions[ver]:
   part=[]
   for rep in [1,2,3]:
    tag=f'repeat-{ver}-s{session}-{case}-r{rep}'
    x=json.loads((root/(tag+'-long64.json')).read_text())
    assert x['computed_tokens']==x['usage']['prompt_tokens']
    assert x['usage']['completion_tokens']==512 and x['usage']['prompt_tokens_details']['cached_tokens']==0
    lp=json.loads((root/(tag+'-logprobs.json')).read_text())
    assert len(lp['tokens'])==512
    x['artifact']=tag
    part.append(x);rows.append(x)
   print(case,ver,'session',session,'PP',round(median(x['pp_tps'] for x in part),2),'TG',round(median(x['tg_tps'] for x in part),2),'drafts',[x['drafts'] for x in part])
  data[case,ver]=rows
  print('ALL',case,ver,'tokens',sorted(set(x['input_tokens'] for x in rows)),'TG',[round(x['tg_tps'],1) for x in rows])
 a,b=[data[case,v] for v in versions]
 reference=a[0]['artifact']
 checks={}
 for suffix in ['long64.txt','logprobs.json']:
  ref=(root/(reference+'-'+suffix)).read_bytes()
  checks[suffix]=[x['artifact'] for x in a+b if (root/(x['artifact']+'-'+suffix)).read_bytes()!=ref]
 r={'case':case,'prompt_tokens':a[0]['input_tokens'],'differences':checks}
 for ver,rows in [(versions[0],a),(versions[1],b)]:
  r[ver]={k:median(x[k] for x in rows) for k in ['pp_tps','tg_tps','step_ms','drafts','acceptance']}
 r['pp_change_percent']=100*(r[versions[1]]['pp_tps']/r[versions[0]]['pp_tps']-1)
 r['tg_change_percent']=100*(r[versions[1]]['tg_tps']/r[versions[0]]['tg_tps']-1)
 report.append(r)
 print('RESULT',json.dumps(r))
(root/'dual-remeasure-summary.json').write_text(json.dumps(report,indent=2))
