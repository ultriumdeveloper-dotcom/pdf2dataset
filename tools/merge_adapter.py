"""Fold a LoRA adapter into its base model and save a plain model folder (for GGUF export).

    python tools/merge_adapter.py --base ~/flash/models/BioMistral-7B \
        --adapter ~/flash/adapters/pathology_v2r2/final --out ~/flash/merged/pathology_v2r2
"""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
base, adapter, out = (str(Path(x).expanduser()) for x in (a.base, a.adapter, a.out))
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu", use_kernels=False)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print("MERGED", out)
