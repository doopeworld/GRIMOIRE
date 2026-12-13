import json, pathlib, sys, time, urllib.request, os, subprocess

root = pathlib.Path(__file__).parent
tag = sys.argv[1]
base = 'http://127.0.0.1:8018'
def get(path):
    return urllib.request.urlopen(base+path, timeout=10).read().decode()
for _ in range(180):
    container = os.environ.get('BENCH_CONTAINER')
    if container and subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',container],text=True).strip() != 'true':
        raise RuntimeError('Benchmark server exited before becoming healthy')
    try:
        get('/health')
        break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError('server unavailable')
parts = [[int(i) for i in line.split(',')] for line in (root/'prefill.ids').read_text().splitlines()]
head, document, _ = parts
tail = [int(i) for i in (root/'struct.ids').read_text().strip().split(',')][3:]
body_n = 65536-len(head)-2-len(tail)
ids = head+(document*((body_n+len(document)-1)//len(document)))[:body_n]+[198,198]+tail
assert len(ids)==65536
body = dict(model='qwen4-35b-a3b-w8a16', prompt=ids, max_tokens=512, temperature=0, seed=42,
            stream=True, stream_options={'include_usage':True}, logprobs=5)

case=os.environ.get('TEST_CASE','json64k')
if case=='code':
    source=(root/'engine/tools/bench/corpus/engine/code/02-server.cpp').read_text()
    body['prompt']=source[:12000]+'\nContinue the implementation with detailed C++ code and comments.\n'
elif case=='prose':
    source=(root/'engine/README.md').read_text()
    body['prompt']=source[:18000]+'\nExplain the architecture and performance tradeoffs in detail.\n'
elif case!='json64k':
    raise ValueError(case)
body['ignore_eos']=True
before = get('/metrics')
start = time.monotonic()
first = None
texts = []
lps = {}
usage = None
req = urllib.request.Request(base+'/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req, timeout=600) as response:
    for line in response:
        if not line.startswith(b'data: '):continue
        line=line[6:].strip()
        if line==b'[DONE]':break
        event=json.loads(line)
        if event.get('usage'):usage=event['usage']
        for choice in event.get('choices',[]):
            lp = choice.get('logprobs')
            if lp:
                for key, values in lp.items():
                    if isinstance(values, list): lps.setdefault(key, []).extend(values)
            txt=choice.get('text','')
            if txt:
                if first is None:first=time.monotonic()
                texts.append(txt)
finish=time.monotonic()
after=get('/metrics')
def numbers(s):
    out={}
    for l in s.splitlines():
        if l and not l.startswith('#'):
            k,v=l.rsplit(' ',1);out[k]=float(v)
    return out
b,a=numbers(before),numbers(after)
delta={k:v-b.get(k,0) for k,v in a.items()}
num=lambda prefix:sum(v for k,v in delta.items() if k.split('{')[0]==prefix)
pp_s=sum(v for k,v in delta.items() if k.startswith('xenithium:loop_seconds_total{') and 'phase="prefill"' in k)
drafts=num('vllm:spec_decode_num_drafts_total')
accepted=num('vllm:spec_decode_num_accepted_tokens_total')
offered=num('vllm:spec_decode_num_draft_tokens_total')
steps=num('xenithium:step_seconds_count')
rec=dict(tag=tag,case=case,input_tokens=usage["prompt_tokens"],usage=usage,wall_s=finish-start,ttft_s=first-start,
         tg_tps=(usage['completion_tokens']-1)/(finish-first),
         computed_tokens=num('xenithium:prompt_tokens_computed_total'),pp_s=pp_s,
         pp_tps=usage["prompt_tokens"]/pp_s,steps=steps,step_ms=1000*num('xenithium:step_seconds_sum')/steps,
         drafts=drafts,accepted=accepted,offered=offered,acceptance=accepted/offered,
         metric_delta=delta)
(root/(tag+'-long64.json')).write_text(json.dumps(rec,indent=2))
(root/(tag+'-long64.txt')).write_text(''.join(texts))
(root/(tag+'-logprobs.json')).write_text(json.dumps(lps))
print(json.dumps({k:v for k,v in rec.items() if k!='metric_delta'}),flush=True)
