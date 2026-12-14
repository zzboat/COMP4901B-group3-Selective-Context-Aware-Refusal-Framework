#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
exec 9>logs/pipeline.lock
flock -n 9 || exit 0
source .venv/bin/activate
export PYTHONUNBUFFERED=1
echo $$ > logs/supervisor.pid
state(){ echo "$(date -Is) $*" | tee logs/STATUS; }
trap 'state "FAILED line=$LINENO, see logs/supervisor.log and logs/run"' ERR
alive(){ [[ -n "${1:-}" ]] && ps -p "$1" -o args= 2>/dev/null | grep -Fq "$2"; }
state "RUNNING weights, inference and scoring"
(
  while alive "${1:-}" 'study/parallel_fetch.py'; do sleep 15; done
  for pass in {1..5}; do
    if python study/verify.py >logs/model-check 2>&1; then echo 'All models verified'; exit 0; fi
    echo "$(date -Is) resuming downloads $pass"
    python study/parallel_fetch.py >> logs/chunks 2>&1 || true
    sleep 10
  done
  python study/verify.py
) &
fetchpid=$!
while alive "${2:-}" 'study/pipeline.sh'; do
  if ! kill -0 "$fetchpid" 2>/dev/null; then wait "$fetchpid"; break; fi
  sleep 15
done
wait "$fetchpid"
while alive "${2:-}" 'study/pipeline.sh'; do sleep 15; done
if ! grep -qx 'INFERENCE FINISHED' logs/run; then
  for attempt in {1..4}; do
    state "RUNNING resuming inference attempt $attempt"
    if bash study/pipeline.sh >>logs/run 2>&1; then break; fi
    sleep 20
  done
fi
grep -qx 'INFERENCE FINISHED' logs/run
state 'RUNNING paired bootstrap, verification and export'
python study/analyze.py
python study/demo_data.py
python study/verify.py --results >logs/result-check
python -m unittest discover -v >logs/tests 2>&1
tar -czf results/COMP4901B-run.tar.gz results/study study scripts src configs tests data/manifest.json README.md LICENSE logs/run logs/tests logs/result-check
sha256sum results/COMP4901B-run.tar.gz >results/COMP4901B-run.tar.gz.sha256
state "DONE results/study and results/COMP4901B-run.tar.gz"
