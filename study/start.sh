#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
nohup setsid -f bash study/autopilot.sh "$@" </dev/null >>logs/supervisor.log 2>&1
