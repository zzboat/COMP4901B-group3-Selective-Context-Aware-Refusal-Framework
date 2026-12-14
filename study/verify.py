"""Verify model files and any local raw data against the delivered hashes."""
from pathlib import Path
import hashlib,json,sys
def check(p,digest):
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(p)
for manifest in sorted(Path('study/manifests').glob('*.json')):
    for e in json.load(manifest.open())['Data']['Files']:
        if '/' in e['Path'] or e['Path']=='.gitattributes' or not e['Size']:continue
        check(Path('models')/manifest.stem/e['Path'],e['Sha256'])
    print('Verified',manifest.stem,flush=True)
if '--results' in sys.argv:
    for name,h in json.load(open('results/study/sha256.json')).items():check(Path(name),h)
    print('Verified run inputs, code and all raw output files.')
