"""Download only public files and require the original content hashes."""
import json,sys,urllib.request,hashlib
from pathlib import Path
sources=['https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv',
         'https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv',
         'https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-toxic.csv']
for entry,url in zip(json.load(open('data/manifest.json'))['datasets'][:3],sources,strict=True):
    dest=Path(entry['path'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    data=dest.read_bytes() if dest.exists() else urllib.request.urlopen(url,timeout=60).read()
    if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('Unexpected checksum '+str(dest))
    if not dest.exists():dest.write_bytes(data)
    print('verified',dest)
