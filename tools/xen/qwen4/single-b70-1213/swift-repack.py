"""Rearrange compressed-tensors symmetric g128 into the engine's GPTQ matrix layout. No requantization."""
from pathlib import Path
import json,struct,sys,mmap,shutil,os,time,collections
sys.path.insert(0,str(Path(__file__).parent/'swift-deps'))
import numpy as np
src=Path('/mnt/models/Swift-Qwen4-35B-A3B-W4A16-AutoRound')
dst=Path('/mnt/models/Swift-Qwen4-35B-A3B-W4A16-AutoRound-xen-g128')
dst.mkdir(exist_ok=True)
meta=json.loads((src/'config.json').read_text())
w=meta['quantization_config']['config_groups']['group_0']['weights']
assert w['num_bits']==4 and w['group_size']==128 and w['symmetric'] and w['strategy']=='group' and w['type']=='int'
index=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
def op(path):
 with path.open('rb') as f:
  size=struct.unpack('<Q',f.read(8))[0]
  hdr=json.loads(f.read(size))
  hdr.pop('__metadata__',None)
  return hdr,size+8,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
def view(mapping,offset,v,dt):
 a,b=v['data_offsets']
 arr=np.ndarray(v['shape'],dtype=dt,buffer=mapping,offset=offset+a)
 assert arr.nbytes==b-a
 return arr
start=time.monotonic()
by_name={};fp8=[];orig={}
for file in sorted(set(index.values())):
 assert Path(file).name==file
 if file=='model-mtp.safetensors':continue
 h,pos,mm=op(src/file)
 orig[file]=(h,pos,mm)
 if file.startswith('model-fp8-ple-'):
  fp8.append(file)
  if not (dst/file).is_symlink():os.symlink(src/file,dst/file)
 for name,v in h.items():
  assert name not in by_name and index[name]==file
  by_name[name]=(file,v)
assert set(by_name)=={name for name in index if not name.startswith('mtp.')}
def read(name,dt):
 file,v=by_name[name]
 _,off,mm=orig[file]
 return view(mm,off,v,dt)
counts=collections.Counter()
outmap={}
total=0
for file,(h,orig_offset,mm) in orig.items():
 if file in fp8:
  for name in h:outmap[name]=file
  total+=len(mm)-orig_offset
  continue
 new={};ops=[];end=0
 def emit(name,dtype,shape,kind,source,nbytes):
  global end
  assert name not in outmap
  new[name]=dict(dtype=dtype,shape=shape,data_offsets=[end,end+nbytes])
  end+=nbytes
  ops.append((name,kind,source))
  outmap[name]=file
 for name,v in h.items():
  if name.endswith(('.weight_scale','.weight_shape')):
   assert name.rsplit('.',1)[0]+'.weight_packed' in by_name
   continue
  if name.endswith('.weight_packed'):
   p=name[:-len('weight_packed')]
   n,k8=v['shape']
   assert v['dtype']=='I32' and n%8==0 and k8%16==0
   assert tuple(read(p+'weight_shape','<i8'))==(n,k8*8)
   sc=by_name[p+'weight_scale'][1]
   assert sc['dtype']=='F16' and sc['shape']==[n,k8//16],(name,sc)
   emit(p+'qweight','I32',[k8,n],'trans32',name,n*k8*4)
   emit(p+'qzeros','I32',[k8//16,n//8],'sym',None,(k8//16)*(n//8)*4)
   emit(p+'scales','F16',[k8//16,n],'trans16',p+'weight_scale',n*(k8//16)*2)
  else:
   a,b=v['data_offsets']
   emit(name,v['dtype'],v['shape'],'raw',name,b-a)
 total+=end
 path=dst/file
 tmp=dst/(file+'.new')
 if not path.exists():
  header=json.dumps({'__metadata__':{'format':'pt'},**new},separators=(',',':')).encode()
  header+=b' '*(-len(header)%8)
  with tmp.open('wb',buffering=1048576) as out:
   out.write(struct.pack('<Q',len(header)));out.write(header)
   for name,kind,source in ops:
    if kind=='raw':
     a,b=h[source]['data_offsets']
     out.write(memoryview(mm)[orig_offset+a:orig_offset+b])
    elif kind=='sym':out.write(np.full(new[name]['shape'],0x77777777,dtype='<u4'))
    else:out.write(np.ascontiguousarray(read(source,'<u4' if kind=='trans32' else '<u2').T))
   assert out.tell()==8+len(header)+end
  tmp.rename(path)
 dest,offset,dm=op(path)
 assert dest==new and len(dm)==offset+end
 for name,kind,source in ops:
  if kind=='raw':
   a,b=h[source]['data_offsets'];c,e=dest[name]['data_offsets']
   assert np.array_equal(np.frombuffer(mm,'u1',b-a,orig_offset+a),np.frombuffer(dm,'u1',e-c,offset+c))
  elif kind=='sym':
   assert np.all(view(dm,offset,dest[name],'<u4')==0x77777777)
  else:
   dt='<u4' if kind=='trans32' else '<u2'
   assert np.array_equal(view(dm,offset,dest[name],dt).T,read(source,dt)),name
  counts[kind]+=1
 dm.close()
 print('checked',file,dict(counts),round(time.monotonic()-start,2),flush=True)
assert counts['trans32']==counts['trans16']==counts['sym']==30850
assert len(outmap)==len(by_name)
meta['quantization_config']=dict(bits=4,group_size=128,sym=True,act_bits=16,packing_format='auto_round:auto_gptq',quant_method='gptq')
for name in ['LICENSE','tiktoken.model','tokenizer_config.json','generation_config.json','processor_config.json','preprocessor_config.json']:
 shutil.copyfile(src/name,dst/name)
base=src.parent/'qwen4-xen-rel'
assert (base/'tiktoken.model').read_bytes()==(src/'tiktoken.model').read_bytes()
shutil.copyfile(base/'tokenizer.json',dst/'tokenizer.json')
(dst/'config.json').write_text(json.dumps(meta,indent=2))
(dst/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total),weight_map=outmap),indent=2))
print('Swift g128',len(outmap),'target tensors',total,'bytes incl',len(fp8),'original PLE shards. Passed every comparison.')
