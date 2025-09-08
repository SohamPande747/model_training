#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
train_stt_lora_qlora.py
Implements Full FT (baseline), LoRA, and QLoRA fine-tuning for Whisper-Tiny on small ASR subsets.
Matches the PDF deliverables: training script, configs, WER evaluation, memory/time logs.  :contentReference[oaicite:1]{index=1}
"""

import os
import time
import json
import math
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import numpy as np
import evaluate
import soundfile as sf

from datasets import load_dataset, Audio
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

# PEFT / LoRA / QLoRA
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from bitsandbytes import __version__ as bnb_version  # noqa: F401
from transformers import BitsAndBytesConfig


# ----------------------------
# Utility: Simple text normalizer
# ----------------------------
import re
def normalize_text(s: str, do_lower=True, remove_punct=True):
    if do_lower:
        s = s.lower()
    if remove_punct:
        s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ----------------------------
# Data collator for Whisper
# ----------------------------
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Separate inputs and labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Replace padding with -100 to ignore loss on padded tokens
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )

        batch["labels"] = labels
        return batch


# ----------------------------
# Load small dataset subset
# ----------------------------
def load_small_asr_dataset(
    name: str,
    config: Optional[str],
    split_train: str,
    split_eval: str,
    sample_pct: float,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
) -> Dict[str, Any]:
    if name == "librispeech_asr":
        ds_train = load_dataset("librispeech_asr", config or "clean", split=split_train)
        ds_eval  = load_dataset("librispeech_asr", config or "clean", split=split_eval)
        audio_col = "audio"
        text_col  = "text"
        sampling_rate = 16000
    elif name == "common_voice_16_1":
        # English subset
        ds_train = load_dataset("mozilla-foundation/common_voice_16_1", "en", split=split_train)
        ds_eval  = load_dataset("mozilla-foundation/common_voice_16_1", "en", split=split_eval)
        audio_col = "audio"
        text_col  = "sentence"
        sampling_rate = 16000
    else:
        raise ValueError(f"Unknown dataset: {name}")

    # Take a small fraction for speed (resource-constrained device)
    if sample_pct and 0 < sample_pct < 1.0:
        ds_train = ds_train.shuffle(seed=42).select(range(max(1, int(len(ds_train) * sample_pct))))
        ds_eval  = ds_eval.shuffle(seed=123).select(range(max(1, int(len(ds_eval) * sample_pct))))

    if max_train_samples is not None:
        ds_train = ds_train.select(range(min(max_train_samples, len(ds_train))))
    if max_eval_samples is not None:
        ds_eval = ds_eval.select(range(min(max_eval_samples, len(ds_eval))))

    # Ensure audio decoding at 16kHz for Whisper
    ds_train = ds_train.cast_column(audio_col, Audio(sampling_rate=sampling_rate))
    ds_eval  = ds_eval.cast_column(audio_col,  Audio(sampling_rate=sampling_rate))

    return {
        "train": ds_train,
        "eval": ds_eval,
        "audio_col": audio_col,
        "text_col": text_col,
    }


# ----------------------------
# Preprocess + tokenization
# ----------------------------
def prepare_processor(model_name: str) -> WhisperProcessor:
    processor = WhisperProcessor.from_pretrained(model_name)
    # Force English + transcription task for tiny.en (no translation)
    forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
    processor.tokenizer._decoder_prompt_ids = forced_decoder_ids
    return processor


def preprocess_batch(batch, audio_col, text_col, processor: WhisperProcessor,
                     do_lower_case=True, remove_punctuation=True):
    # 1) Audio to log-mel
    audio = batch[audio_col]
    # audio is dict with "array", "sampling_rate"
    input_features = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    # 2) Text to ids
    text = batch[text_col]
    text = normalize_text(text, do_lower=do_lower_case, remove_punct=remove_punctuation)
    labels = processor.tokenizer(text).input_ids

    return {"input_features": input_features, "labels": labels}


# ----------------------------
# Build model for each variant
# ----------------------------
def build_model(
    variant: str,
    base_model: str,
    lora_args: Optional[Dict[str, Any]] = None,
    qlora_args: Optional[Dict[str, Any]] = None,
) -> WhisperForConditionalGeneration:

    quantization_config = None
    if variant == "qlora":
        compute_dtype = torch.float16 if (qlora_args or {}).get("bnb_4bit_compute_dtype", "float16") == "float16" else torch.bfloat16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=(qlora_args or {}).get("bnb_4bit_use_double_quant", True),
            bnb_4bit_quant_type=(qlora_args or {}).get("bnb_4bit_quant_type", "nf4"),
        )

    model = WhisperForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
        device_map="auto" if (variant in ["qlora"]) else None,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
    )

    if variant in ["lora", "qlora"]:
        # Prepare for k-bit training if quantized
        if variant == "qlora":
            model = prepare_model_for_kbit_training(model)

        lcfg = LoraConfig(
            r=(lora_args or {}).get("lora_r", 16),
            lora_alpha=(lora_args or {}).get("lora_alpha", 32),
            lora_dropout=(lora_args or {}).get("lora_dropout", 0.05),
            target_modules=(lora_args or {}).get("target_modules", ["q_proj","v_proj","k_proj","out_proj","fc1","fc2"]),
            bias="none",
            task_type="SEQ_2_SEQ_LM",
        )
        model = get_peft_model(model, lcfg)

        # Show trainable params
        try:
            model.print_trainable_parameters()
        except Exception:
            pass

    return model


# ----------------------------
# Compute metrics (WER)
# ----------------------------
def build_metric_fn(processor: WhisperProcessor, do_lower: bool, rm_punct: bool):
    wer_metric = evaluate.load("wer")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):  # some HF versions return (logits,)
            logits = logits[0]

        pred_ids = np.argmax(logits, axis=-1)
        # Replace -100 in labels since we can't decode them
        labels = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)

        pred_str = [normalize_text(s, do_lower, rm_punct) for s in pred_str]
        label_str = [normalize_text(s, do_lower, rm_punct) for s in label_str]

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


# ----------------------------
# Logging helpers
# ----------------------------
def get_gpu_mem_mb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        peak = torch.cuda.max_memory_allocated()
        return int(peak / (1024**2))
    return -1


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    # Load YAML
    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))

    variant = cfg["variant"]
    base_model = cfg["base_model"]
    out_dir = cfg["output_dir"]

    # Dataset
    data = load_small_asr_dataset(
        name=cfg.get("dataset_name", "librispeech_asr"),
        config=cfg.get("dataset_config"),
        split_train=cfg.get("dataset_split_train", "validation"),
        split_eval=cfg.get("dataset_split_eval", "validation"),
        sample_pct=float(cfg.get("sample_pct", 0.01)),
        max_train_samples=cfg.get("max_train_samples"),
        max_eval_samples=cfg.get("max_eval_samples"),
    )

    processor = prepare_processor(base_model)

    # Map preprocessing
    def _map_fn(batch):
        return preprocess_batch(
            batch,
            data["audio_col"],
            data["text_col"],
            processor,
            do_lower_case=cfg.get("do_lower_case", True),
            remove_punctuation=cfg.get("remove_punctuation", True),
        )

    train_ds = data["train"].map(_map_fn)
    eval_ds  = data["eval"].map(_map_fn)

    # Drop columns HF can't handle automatically
    cols_to_remove = list(set(train_ds.column_names) - {"input_features", "labels"})
    if cols_to_remove:
        train_ds = train_ds.remove_columns([c for c in cols_to_remove if c in train_ds.column_names])
        eval_ds  = eval_ds.remove_columns([c for c in cols_to_remove if c in eval_ds.column_names])

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # Build model
    model = build_model(
        variant=variant,
        base_model=base_model,
        lora_args={
            "lora_r": cfg.get("lora_r", 16),
            "lora_alpha": cfg.get("lora_alpha", 32),
            "lora_dropout": cfg.get("lora_dropout", 0.05),
            "target_modules": cfg.get("target_modules"),
        },
        qlora_args={
            "bnb_4bit_compute_dtype": cfg.get("bnb_4bit_compute_dtype", "float16"),
            "bnb_4bit_use_double_quant": cfg.get("bnb_4bit_use_double_quant", True),
            "bnb_4bit_quant_type": cfg.get("bnb_4bit_quant_type", "nf4"),
        } if variant == "qlora" else None
    )

    # Decoder prompts (English, transcribe)
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
    model.config.suppress_tokens = []  # avoid suppressing symbols for tiny.en small runs

    # Training args
    training_args = Seq2SeqTrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 8),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        learning_rate=cfg.get("learning_rate", 2e-4),
        fp16=cfg.get("fp16", False),
        bf16=cfg.get("bf16", False),
        evaluation_strategy=cfg.get("evaluation_strategy", "steps"),
        eval_steps=cfg.get("eval_steps", 100),
        save_steps=cfg.get("save_steps", 100),
        save_total_limit=cfg.get("save_total_limit", 2),
        logging_steps=cfg.get("log_every_steps", 25),
        report_to=["none"],  # keep it simple on Nano
        predict_with_generate=True,
        generation_max_length=225,
        do_eval=True,
        remove_unused_columns=False,
    )

    compute_metrics = build_metric_fn(
        processor,
        do_lower=cfg.get("do_lower_case", True),
        rm_punct=cfg.get("remove_punctuation", True),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        tokenizer=processor.tokenizer,
        compute_metrics=compute_metrics,
    )

    # Log file
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "experiment_log.jsonl")

    # Measure time + peak memory
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_result = trainer.train()
    t1 = time.time()
    wall_train_s = t1 - t0
    peak_mem_mb = -1
    if torch.cuda.is_available():
        peak_mem_mb = int(torch.cuda.max_memory_allocated() / (1024**2))

    metrics_train = train_result.metrics
    metrics_eval = trainer.evaluate()

    # Persist metrics
    trainer.save_model()
    processor.tokenizer.save_pretrained(out_dir)
    processor.feature_extractor.save_pretrained(out_dir)

    with open(os.path.join(out_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics_train, f, indent=2)
    with open(os.path.join(out_dir, "eval_metrics.json"), "w") as f:
        json.dump(metrics_eval, f, indent=2)

    # Append concise log row
    row = {
        "variant": variant,
        "base_model": base_model,
        "wall_train_s": round(wall_train_s, 2),
        "peak_mem_mb": peak_mem_mb,
        "train_loss": float(metrics_train.get("train_loss", np.nan)),
        "eval_wer": float(metrics_eval.get("eval_wer", np.nan)),
        "num_train_epochs": training_args.num_train_epochs,
        "per_device_train_bs": training_args.per_device_train_batch_size,
        "timestamp": int(time.time()),
    }
    append_jsonl(log_path, row)

    # Also print a small summary
    print("\n=== SUMMARY ===")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
