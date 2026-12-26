#!/bin/bash
# Download a Hugging Face model repo to a folder, several files at a time, resumable.
# Run on a LOGIN node with the IITD proxy on (bash ~/proxy.sh in another window).
# It never uses a GPU, so it costs nothing on the project.
#
#   bash hpc/hf_download.sh Qwen/Qwen3-32B ~/flash/models/Qwen3-32B 6
#
# Fair use of the shared login node: runs under `nice`, at most STREAMS (default 6)
# downloads at once; re-running continues where it stopped (curl -C -).
set -euo pipefail
REPO=$1; DEST=$2; STREAMS=${3:-6}
: "${https_proxy:=http://proxy62.iitd.ac.in:3128}"; export https_proxy http_proxy=$https_proxy
mkdir -p "$DEST"
curl -sf "https://huggingface.co/api/models/$REPO" | python3 -c '
import json,sys
for s in json.load(sys.stdin)["siblings"]:
    f = s["rfilename"]
    if not f.startswith(("original/", "metal/")):      # the same weights again in other formats (gpt-oss: 130 GB more)
        print(f)' > "$DEST/.files"
echo "$(wc -l < "$DEST/.files") files -> $DEST"
cd "$DEST"
xargs -P "$STREAMS" -I{} sh -c 'mkdir -p "$(dirname "{}")"; nice -n 10 curl -sfL -C - --retry 5 -o "{}" "https://huggingface.co/'"$REPO"'/resolve/main/{}" && echo "done {}"' < .files
echo "ALL_FILES_DONE"
