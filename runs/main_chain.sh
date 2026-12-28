#!/bin/bash
# Locked main test. Every stage resumes. Stops at the first stage that keeps failing. Analysis runs once, after all windows.
cd "$(dirname "$0")/.."; PY=../../.venv/bin/python; LOG=runs/main_chain.log
say() { echo "$(date '+%d %b %H:%M:%S') $*" >> $LOG; }
job() {   # job <name> <tries> <heavy options> -- <command>
  local name=$1 tries=$2 n=0 rc; shift 2
  while :; do
    say "start $name"; python3 ../../scripts/heavy.py --wait 7000 "$@" >> runs/main_$name.log 2>&1; rc=$?; say "end $name exit $rc"
    [ $rc = 0 ] && return
    [ $rc = 75 ] && { sleep 60; continue; }      # no room: not a failure
    n=$((n+1)); [ $n -ge $tries ] && { say "STOPPED at $name"; exit 1; }; sleep 30
  done
}
job fetch 4 --gb 2 --minutes 300 -- $PY run.py main fetch
job prep 1 --gb 4 --minutes 240 -- $PY run.py main prep
job loss 2 --gb 5 --minutes 120 --gpu -- $PY run.py main loss
for c in 12000 16000 20000 24000 28000 34000 40000 45000 56000 60000 66000 72000 76000 80000 86000 92000; do
  job grad_$c 3 --gb 5 --minutes 180 --gpu -- $PY run.py main grad $c
done
job analyse 1 --gb 4 --minutes 60 -- $PY run.py main analyse
say "ALL DONE"
