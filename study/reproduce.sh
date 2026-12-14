#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs data/raw results/study
python study/get_public.py
python study/parallel_fetch.py
python study/verify.py
python -m unittest discover -v 2>&1 | tee logs/tests
bash study/pipeline.sh 2>&1 | tee logs/run
python study/analyze.py
python study/sensitivity.py
python study/export.py
python study/check_tables.py
python study/demo_data.py
python study/verify.py --results
