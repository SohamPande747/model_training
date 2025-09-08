#!/usr/bin/env bash
set -e

# Quick trio run to compare variants
python3 train_stt_lora_qlora.py --config configs/baseline.yaml
python3 train_stt_lora_qlora.py --config configs/lora.yaml
python3 train_stt_lora_qlora.py --config configs/qlora.yaml

echo "Done. See outputs/*/ for metrics and experiment_log.jsonl rows."
