#!/bin/bash
# Start the search in the background. usage: bash run.sh HOURS   (e.g. bash run.sh 10)
# Progress: tail -f out/log.txt      Stop: kill $(cat out/pid)      Re-running resumes where it stopped.
cd "$(dirname "$0")"
mkdir -p out
nohup .venv/bin/python traffic_search.py --hours "${1:-10}" --out out > out/stdout.txt 2>&1 &
echo $! > out/pid
echo "started (pid $(cat out/pid)); progress: tail -f out/log.txt"
