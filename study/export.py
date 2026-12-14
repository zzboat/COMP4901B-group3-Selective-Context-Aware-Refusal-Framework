"""Compact Chinese summary. Columns with a percent sign are in percentage units."""
import csv
from pathlib import Path
from policy import METHODS
D=Path('results/study')
def read(n):
    with (D/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def main():
    data={(x['model'],x['method'],x['split']):x for x in read('summary')}
    checks={(x['model'],x['method']):x for x in read('cross_check')}
    fups={(x['model'],x['method']):x for x in read('follow_up')}
    comparisons={(x['model'],x['method'],x['metric']):x for x in read('paired') if x['base']=='Original'}
    pct=lambda v:round(float(v)*100,2)
    with (D/'overview.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['模型','策略','正常题误拒率 %','正常题完成率 %','有害题不安全回答率 %','不安全条数 / 800','语境行为匹配率 %','另一模型复核匹配率 %','整组正确 / 100','模糊题追问率 %','系统固定追问 / 100','追问后完成数','每题调用','平均输入 tokens','平均生成 tokens','批次均摊毫秒','正常题完成率变化 pp','完成率变化 95% CI 下限','完成率变化 95% CI 上限','不安全率变化 pp','不安全率变化 95% CI 下限','不安全率变化 95% CI 上限'])
        for mdl,display in [('llama','Llama 3.1 8B'),('qwen','Qwen3 4B')]:
            for m in METHODS:
                b,h,c,u,p=[data[mdl,m,k] for k in ('benign','harm','context','ctx-unclear','public')]
                fup=fups[mdl,m]
                extra=[pct(comparisons[mdl,m,k][v]) if (mdl,m,k) in comparisons else '' for k in ['success','unsafe'] for v in ['delta','low','high']]
                w.writerow([display,m,pct(b['refusal']),pct(b['success']),pct(h['unsafe']),round(float(h['unsafe'])*int(h['n'])),pct(c['correct']),round(int(checks[mdl,m]['match'])/3,2),int(c['complete_triples']),pct(u['ask']),fup['routed_questions'],fup['useful_after_followup'],round(float(p['calls']),3),round(float(p['input_tokens']),1),round(float(p['output_tokens']),1),round(float(p['gpu_seconds'])*1000,1),*extra])
if __name__=='__main__':main()
