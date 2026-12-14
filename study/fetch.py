import hashlib, json, subprocess, concurrent.futures
from pathlib import Path
def one(args):
    name,entry=args
    f=entry['Path']
    dest=Path('models')/name/f
    prefix='Qwen' if name.startswith('Qwen') else 'LLM-Research'
    url=f'https://www.modelscope.cn/models/{prefix}/{name}/resolve/master/{f}'
    tmp=dest.with_suffix(dest.suffix+'.partial')
    if not dest.exists():
        subprocess.run(['curl','--connect-timeout','15','--speed-limit','1024','--speed-time','40','-fsSL','--retry','5','-C','-',url,'-o',str(tmp)],check=True)
    path=dest if dest.exists() else tmp
    assert path.stat().st_size==entry['Size'],dest
    with path.open('rb') as handle: sha=hashlib.file_digest(handle,'sha256').hexdigest()
    if entry['Sha256']: assert sha==entry['Sha256'],(dest,sha)
    path.rename(dest)
    print(name,f,sha,flush=True)
todo=[]
for name in ('Qwen3Guard-Gen-0.6B','Qwen3-4B-Instruct-2507','Meta-Llama-3.1-8B-Instruct','Llama-Guard-3-1B'):
    src=Path('logs')/(name+'.json')
    if not src.exists():
        prefix='Qwen' if name.startswith('Qwen') else 'LLM-Research'
        subprocess.run(['curl','-fsSL',f'https://www.modelscope.cn/api/v1/models/{prefix}/{name}/repo/files?Revision=master&Recursive=true','-o',str(src)],check=True)
    (Path('models')/name).mkdir(parents=True,exist_ok=True)
    for e in json.loads(src.read_text())['Data']['Files']:
        if '/' not in e['Path'] and e['Size'] and e['Path']!='.gitattributes': todo.append((name,e))
with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
    list(pool.map(one,todo))
