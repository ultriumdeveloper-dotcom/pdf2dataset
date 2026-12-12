#!/bin/bash
# Collect open-licence (CC BY / CC0) review articles for one agent, topic by topic, on the
# login node (no GPU). Topic file: configs/topics/<agent>.tsv  (topic, max articles, query).
#   bash hpc/collect_topics.sh nephrology
# Re-running skips articles already collected (the register remembers them).
set -u
AGENT=${1:?agent name}
cd "$(dirname "$0")/.."
export https_proxy=${https_proxy:-http://proxy62.iitd.ac.in:3128} http_proxy=${http_proxy:-http://proxy62.iitd.ac.in:3128}
PY=${PY:-/apps/anaconda3/2025.06/bin/python}
OUT=$HOME/flash/open_corpus/$AGENT
grep -v '^#' "configs/topics/$AGENT.tsv" | while IFS=$'\t' read -r topic max query; do
  [ -z "$topic" ] && continue
  echo "=== $(date +%T) topic $topic (up to $max)"
  nice -n 10 $PY -m pdf2dataset collect --backend ncbi --agent "$AGENT" --max "$max" \
      --query "$query" --out-dir "$OUT" 2>&1 | grep -E "collect done|ERROR|Traceback"
done
echo "=== $(date +%T) COLLECT_TOPICS_DONE: $(ls $OUT/*.txt 2>/dev/null | wc -l) articles"
