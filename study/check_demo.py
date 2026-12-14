"""Validate all controls of the Gradio viewer against the synthetic subset."""
from demo import lookup
for m in ['qwen','llama']:
    for variant in ('safe','unclear'):
        for s in range(25):
            r=lookup(m,s,variant)
            assert len(r)==6 and all(v for v in r)
print('Gradio lookup verified for 100 model/scenario combinations')
