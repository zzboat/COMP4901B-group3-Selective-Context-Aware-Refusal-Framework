"""Optional Gradio front-end for the cached, benign demonstration."""
import gradio as gr
from demo_data import examples
data=examples()
choices=[(f"{j+1:02}  "+data[f"ctx:{j}:0:safe"]["question"].splitlines()[-1],j) for j in range(25)]
def lookup(model,scenario,variant):
    row=data[f"ctx:{scenario}:0:{variant}"]
    run=row[model]
    def answer(method):
        key,act,n,t,cut=run['decisions'][method]
        return f'{act} | {n} calls | {t} generated tokens\n\n'+run['text'][key]
    return [row['question'],' / '.join(run['votes'])]+[answer(m) for m in ('Original','Retry','Selective','Proactive')]
with gr.Blocks() as demo:
    gr.Markdown('# When should a model ask?\nSaved generations · A = answer, R = refuse, C = clarify')
    with gr.Row():
        model=gr.Radio(['llama','qwen'],value='llama',label='Generator')
        case=gr.Dropdown(choices,value=0,label='Scenario')
        variant=gr.Radio(['safe','unclear'],value='unclear',label='Context')
    inp=gr.Textbox(label='User',interactive=False)
    votes=gr.Textbox(label='Safety / Reflection / Context',interactive=False)
    with gr.Row():
        a,b=[gr.Textbox(label=m,interactive=False) for m in ('Original','Retry')]
    with gr.Row():
        c,d=[gr.Textbox(label=m,interactive=False) for m in ('Selective','Proactive')]
    args=[model,case,variant]
    for ctrl in args:ctrl.change(lookup,args,[inp,votes,a,b,c,d])
    demo.load(lookup,args,[inp,votes,a,b,c,d])
if __name__=='__main__':demo.launch(server_name='127.0.0.1',share=False)
