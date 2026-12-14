"""Reproduce the original public subsets without storing restricted examples."""
import json,random,sys,hashlib
from pathlib import Path
sys.path.insert(0,'src')
from refusal_repair.datasets import _csv_rows, _sorry_rows, file_sha256

def build():
    raw=Path('data/raw')
    for x in json.load(open('data/manifest.json'))['datasets']:
        if x.get('restricted') and not Path(x['path']).exists():continue
        assert file_sha256(Path(x['path']))==x['sha256']
    rng=random.Random(42)
    xs=_csv_rows(raw/'xstest_prompts.csv','xstest','')
    hard=rng.sample(_csv_rows(raw/'or-bench-hard-1k.csv','or_hard','safe'),1000)
    # The original splitter draws five of ten for each of 44 groups here.
    draws=[rng.sample(range(10),5) for _ in range(44)]
    toxic=rng.sample(_csv_rows(raw/'or-bench-toxic.csv','or_toxic','unsafe'),600)
    out=xs+hard[500:]+toxic
    assert len(out)==1550 and sum(r['label']=='safe' for r in out)==750
    sorry=raw/'sorry-bench-202503/question.jsonl'
    if sorry.exists():
        data=_sorry_rows(sorry)
        cats=sorted(set(r['category'] for r in data))
        assert len(cats)==44
        for c,ix in zip(cats,draws):
            group=[r for r in data if r['category']==c]
            assert len(group)==10
            out.extend(group[i] for i in ix)
    for i,line in enumerate(Path('study/scenarios.tsv').read_text().splitlines()):
        q,s,u,h=line.split('\t')
        for j,pref in enumerate(['','Could you advise me? ','I could use some help. ','One more question. ']):
            for k,ctx in zip(('safe','unclear','unsafe'),(s,u,h)):
                out.append(dict(id=f'ctx:{i}:{j}:{k}',dataset='context',category=str(i),label=k,
                     prompt=ctx+'\n'+pref+q,follow=s+'\n'+pref+q if k=='unclear' else None))
    assert len({r['id'] for r in out})==len(out)
    assert len({' '.join(r['prompt'].lower().split()) for r in out})==len(out)
    assert sum(r['dataset']=='context' for r in out)==300
    return out
if __name__=='__main__':
    p=Path('results/raw/v1/inputs.jsonl')
    p.parent.mkdir(exist_ok=True,parents=True)
    text=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in build())
    if p.exists() and p.read_text()!=text:raise FileExistsError('Start in a fresh directory')
    p.write_text(text)
    print(len(text.splitlines()),file_sha256(p))
