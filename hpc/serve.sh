#!/bin/bash
# serve.sh - start ANY model profile from configs/llm/ with vLLM on this job's GPU, and stop it
# when the job ends. Sourced by the job scripts (generate.pbs, validate.pbs, open_test.pbs):
#
#   source "$P2D/hpc/serve.sh"
#   serve_profile gpt_oss_120b_local 30100 "$LOGS/open_write.vllm.log"
#   ... then talk to http://127.0.0.1:30100/v1 with the same profile (--llm / --writer / --judge)
#
# Everything about a model is in its profile, so a job never hard-codes one:
#   llm.model        the name the server answers to (also recorded in every pair / grade)
#   serve.model_dir  the downloaded weights (bash hpc/hf_download.sh <repo> <dir>)
#   serve.vllm_args  extra vLLM options (context length, reasoning parser, ...)
#   serve.env        the Python env with vLLM. ~/flash/vllm-env is never changed; models that need
#                    a newer vLLM name ~/flash/vllm-judge-env. VLLM_ENV=<dir> overrides it.
# Only one model per GPU: a job that needs two (writer + checker) runs as two jobs. The RL loop's GRPO job has two GPUs
# and picks one for each server with CUDA_VISIBLE_DEVICES.

profile_get() {   # profile_get <profile> <dotted key>  -> prints the value ("" if missing)
  "$HOME/flash/vllm-env/bin/python" - "$P2D/configs/llm/$1.yaml" "$2" <<'EOF'
import sys, yaml
v = yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    v = (v or {}).get(k) if isinstance(v, dict) else None
print("" if v is None else v)
EOF
}

gpu_numbers() {   # the job's GPUs as numbers in CUDA_VISIBLE_DEVICES
  # Pragya's PBS gives the job its GPU as a UUID (CUDA_VISIBLE_DEVICES=GPU-...); vLLM 0.11 needs
  # numbers ("invalid literal for int(): 'GPU-...'"). Map each UUID to the index nvidia-smi shows.
  if [[ "${CUDA_VISIBLE_DEVICES:-}" == *GPU-* ]]; then
    local ids="" u i
    for u in ${CUDA_VISIBLE_DEVICES//,/ }; do
      i=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$u" '$2 == u {print $1}')
      [ -n "$i" ] || { echo "cannot find GPU $u in nvidia-smi"; nvidia-smi -L; exit 1; }
      ids+="${ids:+,}$i"
    done
    echo "=== CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES -> $ids"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$ids
  fi
}

wait_for_server() {   # wait_for_server <port> <model name> <log>
  # Look for OUR model's name: if another job's server already has this port, ours has stopped with an error.
  until curl -sf "http://127.0.0.1:$1/v1/models" | grep -qF "\"$2\""; do
    kill -0 $SERVER 2>/dev/null || { echo "model server failed"; tail -30 "$3"; exit 1; }
    sleep 10
  done
  echo "=== $(date +%T) $2 ready on port $1"
}

serve_agent() {   # serve_agent <adapter, or - for none> <port> <log> <share of the GPU's memory> [more vLLM options]
  # BioMistral with a LoRA adapter, for the RL loop. The adapter answers to the name "agent". Only this machine can reach it.
  local adapter=$1 port=$2 log=$3 share=$4; shift 4
  source "$HOME/flash/vllm-env/bin/activate"
  gpu_numbers
  [ "$adapter" = - ] || set -- --lora-modules agent="$adapter" "$@"
  vllm serve "${BASE:-$HOME/flash/models/BioMistral-7B}" --served-model-name base --host 127.0.0.1 --port "$port" \
       --enable-lora --max-lora-rank "${LORA_RANK:-32}" --max-model-len 4096 --gpu-memory-utilization "$share" "$@" > "$log" 2>&1 &
  SERVER=$!; SERVERS="${SERVERS:-} $SERVER"
  trap 'kill $SERVERS 2>/dev/null || true' EXIT
  if [ "$adapter" = - ]; then wait_for_server "$port" base "$log"; else wait_for_server "$port" agent "$log"; fi
}

serve_profile() {   # serve_profile <profile> <port> <log>
  local prof=$1 port=$2 log=$3 dir name args env
  [ -f "$P2D/configs/llm/$prof.yaml" ] || { echo "no profile configs/llm/$prof.yaml"; exit 1; }
  dir=$(profile_get "$prof" serve.model_dir); name=$(profile_get "$prof" llm.model)
  args=$(profile_get "$prof" serve.vllm_args); env=${VLLM_ENV:-$(profile_get "$prof" serve.env)}
  dir=${dir/#\~/$HOME}; env=${env/#\~/$HOME}
  [ -d "$dir" ] || { echo "model $prof not downloaded: $dir is missing (toolkit models.download)"; exit 1; }
  [ -x "$env/bin/vllm" ] || { echo "no vLLM in $env (see README: a separate env for newer models)"; exit 1; }
  source "$env/bin/activate"
  gpu_numbers
  # gpt-oss: vLLM 0.11 downloads a vocabulary file at the start, and GPU nodes have no internet.
  # The model folder holds the same vocabulary, so the file is made from it (once, checksum compared).
  if grep -q '"model_type": *"gpt_oss"' "$dir/config.json" 2>/dev/null; then
    : "${TIKTOKEN_ENCODINGS_BASE:=$HOME/flash/.cache/tiktoken}"
    python "$P2D/tools/harmony_vocab.py" "$dir" "$TIKTOKEN_ENCODINGS_BASE" || { echo "no vocabulary file for $prof"; exit 1; }
    export TIKTOKEN_ENCODINGS_BASE
  fi
  echo "=== $(date +%T) serving $prof ($name) from $dir on port $port: vllm $(vllm --version 2>/dev/null | tail -1)"
  # shellcheck disable=SC2086
  vllm serve "$dir" --served-model-name "$name" --port "$port" --gpu-memory-utilization 0.92 $args > "$log" 2>&1 &
  SERVER=$!; SERVERS="${SERVERS:-} $SERVER"
  trap 'kill $SERVERS 2>/dev/null || true' EXIT
  wait_for_server "$port" "$name" "$log"
}
