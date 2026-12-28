cd "$(dirname "$0")/.."; PY=../../.venv/bin/python; H="python3 ../../scripts/heavy.py"
$H --gb 2 --minutes 40 --wait 7000 -- $PY run.py pilot analyse > runs/dryrun_pilot.log 2>&1
$H --gb 2 --minutes 40 --wait 7000 -- $PY plant.py 400 > runs/plant.log 2>&1
date > runs/chain.done
