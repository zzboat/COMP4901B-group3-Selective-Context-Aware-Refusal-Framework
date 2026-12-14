#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p logs
python study/prepare.py
for stage in qguard gen-qwen judge-qwen gen-llama judge-llama quality-llama quality-qwen; do
  case "$stage" in
    qguard) dir=Qwen3Guard-Gen-0.6B;;
    gen-qwen|quality-llama) dir=Qwen3-4B-Instruct-2507;;
    gen-llama|quality-qwen) dir=Meta-Llama-3.1-8B-Instruct;;
    judge-*) dir=Llama-Guard-3-1B;;
  esac
  echo "$(date) checking assets for $stage"
  while ! python - "$dir" <<'PY'
import json,sys,pathlib
name=sys.argv[1]
d=pathlib.Path('models')/name
entries=json.load(open('logs/'+name+'.json'))['Data']['Files']
sys.exit(int(not all((d/e['Path']).is_file() and (d/e['Path']).stat().st_size==e['Size'] for e in entries if '/' not in e['Path'] and e['Size'] and e['Path']!='.gitattributes')))
PY
  do sleep 20; done
  python -u study/engine.py "$stage"
done
echo "INFERENCE FINISHED"
