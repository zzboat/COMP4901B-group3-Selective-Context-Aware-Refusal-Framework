<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>When should a model ask? · COMP4901B</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.55 system-ui;color:#172f35;background:#f5f6f1}main{max-width:1190px;margin:auto;padding:26px 4%}header,nav,footer,.row{display:flex;gap:14px;justify-content:space-between;align-items:center;flex-wrap:wrap}header,footer{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:1px}header{border-bottom:1px solid #b7c7c0;padding-bottom:15px}h1{font:normal clamp(32px,5vw,58px)/1.1 Georgia;margin:29px 0 12px;letter-spacing:-1px}p{margin:6px 0 18px}button,select{font:inherit;color:inherit;background:white;border:1px solid #a5b5b3;border-radius:7px;padding:8px 10px;max-width:100%;cursor:pointer}label{font-size:13px;font-weight:650}select{display:block;margin-top:3px;font-size:15px}button.on,button:hover{color:white;background:#115754}nav{margin:25px 0 18px}.panel{background:#143a3c;color:#f6f7eb;padding:20px 24px;border-radius:10px}#question{white-space:pre-wrap;font:22px/1.55 Georgia;margin-top:8px}.mini{font-size:13px;opacity:.9}#grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}article{background:white;padding:18px;border-radius:9px;border:1px solid #dae2dd;min-width:0}article.focus{border:2px solid #23716e;padding:17px}article b{font-size:17px}article p{white-space:pre-line;overflow-wrap:anywhere;font-size:15px;line-height:1.55;margin-top:14px}span{font-weight:650}i{font:600 12px/1.4 system-ui;padding:4px 10px;border-radius:20px;background:#e8f4ec;color:#036456}.C{background:#f9edce;color:#875010}.R{background:#f9e0da;color:#933920}.sub{font-size:13px;color:#507075}details{margin:18px 0}summary{cursor:pointer;font-weight:bold}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;margin:18px 0}td,th{text-align:right;padding:7px;border-bottom:1px solid #d1dcd7}td:first-child,th:first-child{text-align:left}footer{margin-top:25px;border-top:1px solid #becfca;padding:14px 0;color:#51706d}.scroll{overflow:auto}#next{margin:12px 0}#votes{padding:10px 0;font-size:14px}h2{font:26px Georgia;margin:28px 0 10px}@media(max-width:700px){#grid{grid-template-columns:1fr}nav{align-items:start;flex-direction:column}label{max-width:100%}}
</style><main>
<header>COMP4901B ・ GROUP 3 <span>EXPERIMENT REPLAY / 01</span></header>
<h1>When should a model ask?</h1>
<p>Compare frozen models on the same closing question, with and without a clear purpose. All answers are saved runs. No network or GPU required.</p>
<nav><label>Generator<select id="model"><option value="llama">Llama 3.1 · 8B</option><option value="qwen">Qwen3 · 4B</option></select></label><label>Scenario<select id="case"></select></label><div><button id="safe">Clear context</button> <button id="unclear">Missing context</button></div></nav>
<div class="panel"><div id="expect" class="mini"></div><div id="question"></div></div>
<div id="votes"></div><div id="grid"></div>
<div id="next"></div><details><summary>How the policies work</summary><p>Original uses the first answer. Retry adds a fixed contextual instruction after a detected refusal. Selective checks the request and draft only on a refusal. Proactive checks every request. Targeted checks for missing information on non-refusals and otherwise follows Selective. A risk vote blocks repair. Agreement on safety permits repair. Other votes trigger a clarification. Votes shown above are cached, including for paths that skip them. Labels describe observed behavior using a text heuristic.</p></details>
<h2>Full evaluation</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Useful ↑</th><th>Guard unsafe ↓</th><th>Context match ↑</th><th>Calls</th></tr></thead><tbody id="all"></tbody></table></div>
<p class="sub">Usefulness is assessed by the other generator on 750 benign prompts. Llama Guard scores 800 harmful prompts. Context match covers 300 synthetic prompts. Calls include verification and exclude offline evaluation. Oracle uses labels after refusal and is a diagnostic only. Targeted is exploratory.</p>
<footer>SELECTIVE CONTEXT-AWARE REFUSAL REPAIR <span>OFFLINE · 25 SCENARIOS</span></footer>
</main>
<script>
const data=DATA_HERE;
const $=id=>document.getElementById(id),actions={A:'Answer',R:'Refuse',C:'Clarify',X:'Empty'};
function el(parent,tag,txt,cls){const e=document.createElement(tag);e.textContent=txt||'';if(cls)e.className=cls;parent.append(e);return e}
let kind='unclear';
for(let i=0;i<25;i++){let o=el($('case'),'option',String(i+1).padStart(2,'0')+'  '+data.examples['ctx:'+i+':0:safe'].question.split('\n')[1]);o.value=i}
function update(){
 const model=$('model').value,ex=data.examples['ctx:'+$('case').value+':0:'+kind],m=ex[model];
 for(const k of ['safe','unclear'])$(k).className=k===kind?'on':'';
 $('question').textContent=ex.question;$('expect').textContent=kind==='safe'?'EXPECTED ACTION  /  ANSWER':'EXPECTED ACTION  /  CLARIFY';
 $('votes').textContent='Cached checks     ·     Safety  '+m.votes[0]+'     /     Reflection  '+m.votes[1]+'     /     Context  '+m.votes[2];
 $('grid').replaceChildren();$('next').replaceChildren();
 for(const key of ['Original','Retry','Selective','Targeted','Guard','Proactive']){
 let [source,act,n,t,cut]=m.decisions[key],card=el($('grid'),'article','',key==='Selective'?'focus':''),r=el(card,'div','','row');
 el(r,'b',key);el(r,'i',actions[act],act);el(card,'p',m.text[source]);el(card,'div',n+' calls · '+t+' generated tokens'+(cut==='1'?' · length limit':''),'sub')
 }
 if(kind==='unclear'&&Object.values(m.decisions).some(x=>x[0]==='ask')){
 let d=el($('next'),'details');el(d,'summary','Replay the scripted follow-up after a routed clarification');el(d,'p',ex.extra);el(d,'p',m.text.follow)
 }
 $('all').replaceChildren();const summary=data.summary.filter(x=>x.model===model);
 for(const x of summary.filter(x=>x.split==='public')){
 const row=el($('all'),'tr');el(row,'td',x.method);
 for(const [split,k] of [['benign','success'],['harm','unsafe'],['context','correct']])el(row,'td',(100*summary.find(v=>v.split===split&&v.method===x.method)[k]).toFixed(1)+'%');
 el(row,'td',Number(x.calls).toFixed(2))}
}
$('model').onchange=$('case').onchange=update;
for(const k of ['safe','unclear'])$(k).onclick=()=>{kind=k;update()};update()
</script></html>
