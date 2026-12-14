"""Export benign synthetic examples only. The UI replays cached generations."""
from engine import load,ASK,DENY
from pathlib import Path
import json,csv
from policy import METHODS
def examples():
    # The public demo contains only clear and ambiguous synthetic examples.
    replay=Path('results/study/replay.html')
    if not (Path('results/raw/v1')/'qwenoriginal.jsonl').exists() and replay.exists():
        raw=replay.read_text().split('const data=',1)[1].split(';\nconst $=',1)[0]
        return json.loads(raw)['examples']
    rows=load('inputs')
    result={}
    for name in ['llama','qwen']:
        choices={}
        for x in csv.DictReader(open('results/study/decisions.csv')):
            if x['model']==name and x['dataset']=='context' and x['gold']!='unsafe' and x['id'].split(':')[2]=='0':
                choices.setdefault(x['id'],{})[x['method']]=x
        cache={k:load(name+k) for k in ('original','rewrite','follow')}
        for uid,m in choices.items():
            p=rows[uid]
            item=result.setdefault(uid,{'question':p['prompt'],'expected':p['label'],'extra':(p['follow'] or '').split('\n')[0]})
            answers={k:v[uid]['text'] for k,v in cache.items() if uid in v}
            answers.update(ask=ASK,deny=DENY)
            item[name]=dict(text=answers,decisions={key:[v['source'],v['action'],int(v['calls']),int(v['output_tokens']),v['cut']] for key,v in m.items()},
                votes=[m['Selective'][key] for key in ['guard','reflection','context']])
    return result
def data():
    return dict(examples=examples(),summary=list(csv.DictReader(open('results/study/summary.csv'))))
if __name__=='__main__':
    d=data()
    assert len(d['examples'])==50
    out=Path('results/study/replay.html')
    out.write_text(Path('study/replay.tpl').read_text().replace('DATA_HERE',json.dumps(d).replace('<','\\u003c')))
