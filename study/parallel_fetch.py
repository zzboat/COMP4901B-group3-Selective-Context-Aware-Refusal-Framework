import concurrent.futures as cf, json, os, time, hashlib, requests, threading
from pathlib import Path
from random import uniform
from collections import Counter
root=Path('models')
CHUNK=8*1024*1024
workers=int(os.environ.get('WORKERS',24))
local=threading.local()
lock=threading.Lock()
pending=Counter()
def file_sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(task):
    name,entry,tmp,a,b=task
    f=entry['Path']
    prefix='Qwen' if name.startswith('Qwen') else 'LLM-Research'
    base=f'https://www.modelscope.cn'
    urls=[f'{base}/api/v1/models/{prefix}/{name}/repo?Revision=master&FilePath={f}',f'{base}/models/{prefix}/{name}/resolve/master/{f}']
    if not hasattr(local,'sess'):local.sess=requests.Session()
    ofs=a
    for k in range(70):
        try:
            with local.sess.get(urls[k%2],headers={'Range':f'bytes={ofs}-{b-1}','Accept-Encoding':'identity'},stream=True,timeout=(9,14)) as r:
                r.raise_for_status()
                if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {ofs}-{b-1}/'),r.headers.get('Content-Range')
                else:assert ofs==0 and b==entry['Size'],r.status_code
                with tmp.open('r+b',buffering=0) as h:
                    h.seek(ofs)
                    for block in r.iter_content(131072):
                        assert ofs+len(block)<=b
                        ofs+=h.write(block)
            if ofs==b:break
        except Exception as err:
            if k%8==4:print('retry',f,a,ofs,str(err)[:100],flush=True)
            time.sleep(uniform(0.2,2))
    if ofs!=b:raise IOError((tmp,a,ofs,b))
    with lock:
        with open(str(tmp)+'.ok','a') as h:h.write(f'{a}\n')
        pending[tmp]-=1
        last=pending[tmp]==0
    if last:
        sha=file_sha(tmp)
        if sha!=entry['Sha256']:raise RuntimeError((tmp,sha,entry['Sha256']))
        tmp.rename(tmp.with_suffix(''))
        print('verified',name,f,sha,flush=True)
# Small JSON files are often served as HTTP 200 regardless of the requested range.
Path('logs').mkdir(exist_ok=True)
jobs=[]
failures=[]
for name in ['Qwen3Guard-Gen-0.6B','Qwen3-4B-Instruct-2507','Llama-Guard-3-1B','Meta-Llama-3.1-8B-Instruct']:
    (root/name).mkdir(parents=True,exist_ok=True)
    manifest=Path('study/manifests')/(name+'.json')
    (Path('logs')/manifest.name).write_bytes(manifest.read_bytes())
    for entry in sorted(json.loads(manifest.read_text())['Data']['Files'],key=lambda e:e['Size']):
        f=entry['Path'];n=entry['Size']
        if '/' in f or not n or f=='.gitattributes':continue
        target=root/name/f
        if target.exists():
            assert file_sha(target)==entry['Sha256']
            continue
        tmp=Path(str(target)+'.partial')
        ok=Path(str(tmp)+'.ok')
        tmp.touch()
        if not f.endswith('.safetensors'):
            jobs.append((name,entry,tmp,0,n))
            pending[tmp]+=1
            continue
        if not ok.exists():
            done=tmp.stat().st_size//CHUNK
            ok.write_text(''.join(str(i*CHUNK)+'\n' for i in range(done)))
        complete=set(map(int,ok.read_text().splitlines()))
        for a in range(0,n,CHUNK):
            if a in complete and a+CHUNK<n:continue
            jobs.append((name,entry,tmp,a,min(n,a+CHUNK)))
            pending[tmp]+=1
start=time.time(); total=0
with cf.ThreadPoolExecutor(workers) as pool:
    futures={pool.submit(download,j):j for j in jobs}
    for i,fut in enumerate(cf.as_completed(futures)):
        j=futures[fut]
        try:fut.result()
        except Exception as err:failures.append(j[1]['Path']);print('ERROR',j[0],j[1]['Path'],str(err),flush=True);continue
        total+=j[-1]-j[-2]
        if i%10==0:print(time.strftime('%T'),i,len(jobs),int(total/1e6),round(total/1e6/(time.time()-start),2),'MB/s',flush=True)

if failures:raise RuntimeError(sorted(set(failures)))
