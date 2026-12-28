cd "$(dirname "$0")/.."; PY=../../.venv/bin/python; H="python3 ../../scripts/heavy.py"
$H --gb 5 --minutes 90 --gpu --wait 7000 -- $PY run.py pilot grad >> runs/pilot_gpu.log 2>&1
$PY damping.py > runs/damping.log 2>&1
$H --gb 4 --minutes 28 --wait 7000 -- $PY run.py pilot analyse > runs/dryrun_pilot.log 2>&1
$H --gb 4 --minutes 28 --wait 7000 -- $PY plant.py 400 > runs/plant.log 2>&1
date > runs/chain.done
