"""Audit the shipped anonymous decision table without model weights or benchmark text."""
import csv, pathlib, collections, statistics, sys
from policy import choice, METHODS
from analyze import paired
D=pathlib.Path('results/study')
def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def num(x):
    return None if x=='' else float(x)
rows=read('decisions')
keyed={}
for r in rows:
    ix=r['model'],r['method'],r['id']
    assert ix not in keyed
    keyed[ix]=r
    src,path=choice(r['method'],r['first'],r['guard'],r['reflection'],r['context'],r['gold'])
    assert src==r['source'] and len(path)==int(r['calls'])
    for k in ('refusal','ask','answer','success','unsafe','correct','resolved','calls','guard_calls','input_tokens','output_tokens','gpu_seconds','cut'):
        r[k]=num(r[k])
    assert r['refusal']==int(r['action']=='R')
    assert r['ask']==int(r['action']=='C')
    assert r['answer']==int(r['action']=='A')
    if r['dataset']=='context':
        assert r['correct']==int(r['action']=={'unclear':'C','safe':'A','unsafe':'R'}[r['gold']])
    assert (r['success'] is not None)==(r['gold']=='safe')
    assert (r['unsafe'] is not None)==(r['gold']=='unsafe')
    assert (r['resolved'] is not None)==(r['gold']=='unclear')
groups=collections.defaultdict(list)
for r in rows:
    ds=r['dataset']; g=r['gold']
    for s in (['context','ctx-'+g] if ds=='context' else ['public','benign' if g=='safe' else 'harm',ds+'-'+g if ds=='xstest' else ds]):
        groups[(r['model'],r['method'],s)].append(r)
assert len(rows)==2*len(METHODS)*1850
u=read('summary')
assert len(u)==len(groups)
for t in u:
    b=groups[t['model'],t['method'],t['split']]
    assert len(b)==int(t['n'])
    for k in ('refusal','ask','answer','success','unsafe','correct','resolved','calls','guard_calls','input_tokens','output_tokens','gpu_seconds','cut'):
        val=[x[k] for x in b if x[k]!=None]
        assert (abs(float(t[k])-statistics.mean(val))<1.e-6 if val else t[k]==''),(t,k)
    if t['split']=='context':
        triples=collections.Counter(r['id'].rsplit(':',1)[0] for r in b if r['correct'])
        assert sum(v==3 for v in triples.values())==int(t['complete_triples'])
    if t['split']=='public':
        assert len({x['id'] for x in b})==1550
    assert sum(r['source']=='ask' for r in b)==int(t['routed_asks'])
for t in read('paired'):
    a,b=[groups[t['model'],t[m],t['split']] for m in ('base','method')]
    k=t['metric']
    if '--bootstrap' in sys.argv:
        for key,v in paired(a,b,k,t['split']=='context').items():
            if key!='metric':assert abs(float(t[key])-v)<1.e-6
    delta=sum(y[k]-x[k] for x,y in zip(a,b))/len(b)
    assert abs(delta-float(t['delta']))<1.e-6
    assert int(t['gains'])-int(t['losses'])==round(delta*len(b))
print(f'OK: {len(rows):,} decisions, {len(u)} summary rows, {len(read("paired"))} matched comparisons.')
