from pathlib import Path
import json,subprocess,hashlib,concurrent.futures,time,sys
root=Path(__file__).parent
d=Path('/mnt/models/Swift-Qwen4-35B-A3B-W4A16-AutoRound')
d.mkdir(exist_ok=True)
sha='63661ce3046e3d1286b36c8a838341e7ec9dfd00'
url='https://huggingface.co/ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound/resolve/'+sha+'/'
t=time.time()
files=json.loads((root/'swift-tree.json').read_text())
def one(f):
 n=f['path']
 if '/' in n or n.startswith('.') or f['type']!='file' or n.endswith(('.py','.sh')):return
 dst=d/n
 tmp=d/(n+'.part')
 for attempt in range(5):
  if not dst.exists() and (not tmp.exists() or tmp.stat().st_size<f['size']):
   r=subprocess.run(['curl','-sSfL','--connect-timeout','12','--speed-limit','16384','--speed-time','30','--retry','2','-C','-','-o',str(tmp),url+n+'?download=true'])
   if r.returncode:time.sleep(3);continue
  p=dst if dst.exists() else tmp
  if p.stat().st_size!=f['size']:raise ValueError(n+' bytes')
  h=hashlib.sha256() if 'lfs' in f else hashlib.sha1(('blob '+str(f['size'])+'\0').encode())
  with p.open('rb') as src:
   for part in iter(lambda:src.read(4194304),b''):h.update(part)
  if h.hexdigest()!=f.get('lfs',f)['oid']:raise ValueError(n+' digest')
  if p!=dst:p.rename(dst)
  print('verified',round(time.time()-t),n,f['size'],flush=True)
  return
 raise ValueError(n+' incomplete')
def order(f):
 n=f['path']
 if n.endswith('.safetensors'):return 2 if 'ple' in n else 1
 return 0
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 for _ in pool.map(one,sorted(files,key=order)):pass
