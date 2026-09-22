#!/bin/bash
# Self-healing GPU autofill for llmc-gpu-2.
# Every CHECK_S seconds: for each GPU with NO compute processes for 2 consecutive
# checks, pop the next unit from the work queue and launch it there. Units are
# resumable (per-question ckpts for labels, per-problem ckpts for pools), so a
# unit landing next to a later ladder worker degrades throughput but never data.
R=/data/llmc-michal/PP2
A=$R/autofill
Q=$A/queue.txt; LK=$A/queue.lock; S=$A/autofill_status.txt
CHECK_S=${CHECK_S:-600}
mkdir -p $A
source $R/venv-tf5/bin/activate
export HF_HOME=$R/hf PYTHONPATH=$R/PoLar TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $R/PoLar
log(){ echo "$(date +%m%d-%H:%M) [autofill] $1" >> $S; }
declare -A IDLE
log "daemon start (check every ${CHECK_S}s)"
while :; do
  # queue empty AND nothing of ours running -> everything is done; idle out
  if [ ! -s $Q ]; then
    busy=$(pgrep -af "python scripts/|bash .*traj_ladder.sh" | grep -v forkserver | grep -cE "label_gen.py|generate_mcts.py|eval_mindskip.py|traj_ladder.sh")
    [ "$busy" -eq 0 ] && { log "queue empty and no work running -- daemon exits"; break; }
  fi
  for g in 0 1 2 3 4 5 6 7; do
    n=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    if [ "${n:-1}" -eq 0 ]; then
      IDLE[$g]=$(( ${IDLE[$g]:-0} + 1 ))
    else
      IDLE[$g]=0
      continue
    fi
    # idle for 2 consecutive checks and work available -> launch
    if [ "${IDLE[$g]}" -ge 2 ] && [ -s $Q ]; then
      unit=$(flock $LK -c "head -1 $Q 2>/dev/null; sed -i '1d' $Q 2>/dev/null")
      [ -z "$unit" ] && continue
      tag=${unit%%|*}; cmd=${unit#*|}
      log "GPU$g idle ${IDLE[$g]} checks -> launching [$tag]"
      CUDA_VISIBLE_DEVICES=$g nohup bash -c "$cmd" >> $A/${tag}.log 2>&1 &
      IDLE[$g]=0
      sleep 20
    fi
  done
  sleep $CHECK_S
done
