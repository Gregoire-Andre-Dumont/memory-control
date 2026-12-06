#!/bin/bash
# usage: run_queue.sh arm1 arm2 ...   runs each arm in turn, twice (the second pass picks up videos downloaded meanwhile)
REPO=/workspace/memory-control
export THESIS_PROJECT=/workspace/thesis-project
export PYTHONPATH=$THESIS_PROJECT HF_HOME=/workspace/.cache/huggingface
mkdir -p $REPO/data/mosev2/logs
for pass in 1 2; do
  for arm in "$@"; do
    $THESIS_PROJECT/.mvenv/bin/python -u $REPO/notebooks/baselines_mosev2.py "$arm" >> $REPO/data/mosev2/logs/$arm.log 2>&1
    echo "$(date) pass $pass $arm exit $?" >> $REPO/data/mosev2/logs/queue.log
  done
done
