from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from src.data_prep import build_training_examples, format_example, load_cv_text
from src.device import detect_torch_device, device_summary


DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_MLX_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TinyLlama on a user CV for work-history Q&A")
    parser.add_argument("--cv_path", type=str, required=True, help="Path to the user CV text file")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL, help="Base TinyLlama model")
    parser.add_argument(
        "--mlx_model",
        type=str,
        default=DEFAULT_MLX_MODEL,
        help="MLX model id/path used when --backend mlx",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/tinyllama-cv-lora", help="Adapter output path")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    return parser.parse_args()


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _is_mlx_installed() -> bool:
    return find_spec("mlx_lm") is not None


def _resolve_backend(requested_backend: str) -> str:
    if requested_backend == "mlx" and not _is_mlx_installed():
        raise RuntimeError(
            "MLX backend requested but mlx-lm is not installed. Install dependencies from requirements.txt."
        )

    if requested_backend in {"torch", "mlx"}:
        return requested_backend

    if _is_apple_silicon() and _is_mlx_installed():
        return "mlx"
    return "torch"


def _build_rows(cv_text: str) -> list[dict[str, str]]:
    qa_pairs = build_training_examples(cv_text)
    return [{"question": x["question"], "answer": x["answer"], "text": format_example(x["question"], x["answer"])} for x in qa_pairs]


def _write_mlx_dataset(rows: list[dict[str, str]], dataset_dir: Path) -> tuple[Path, int, int]:
    dataset_dir.mkdir(parents=True, exist_ok=True)

    total = len(rows)
    if total == 0:
        raise ValueError("No training examples were generated from the CV.")

    if total == 1:
        train_rows = rows
        valid_rows: list[dict[str, str]] = []
    else:
        valid_count = max(1, total // 10)
        train_rows = rows[:-valid_count]
        valid_rows = rows[-valid_count:]

    train_path = dataset_dir / "train.jsonl"
    valid_path = dataset_dir / "valid.jsonl"

    with train_path.open("w", encoding="utf-8") as f_train:
        for row in train_rows:
            payload = {
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ]
            }
            f_train.write(json.dumps(payload, ensure_ascii=False) + "\n")

    with valid_path.open("w", encoding="utf-8") as f_valid:
        for row in valid_rows:
            payload = {
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ]
            }
            f_valid.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return dataset_dir, len(train_rows), len(valid_rows)


def _run_torch_training(args: argparse.Namespace, train_rows: list[dict[str, str]]) -> None:
    dataset = Dataset.from_list([{"text": row["text"]} for row in train_rows])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        tokenized = tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
        )
        tokenized["labels"] = [ids[:] for ids in tokenized["input_ids"]]
        return tokenized

    tokenized_ds = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )

    model = get_peft_model(model, lora_config)
    device = detect_torch_device()
    model.to(device)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=2,
        save_strategy="epoch",
        report_to="none",
        fp16=(device == "cuda"),
        bf16=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=default_data_collator,
    )

    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def _run_mlx_training(args: argparse.Namespace, train_rows: list[dict[str, str]]) -> None:
    dataset_dir = Path(args.output_dir) / "mlx_dataset"
    _, train_count, valid_count = _write_mlx_dataset(train_rows, dataset_dir)

    steps_per_epoch = max(1, (train_count + max(args.batch_size, 1) - 1) // max(args.batch_size, 1))
    iters = max(1, steps_per_epoch * max(args.epochs, 1))

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--train",
        "--model",
        args.mlx_model,
        "--data",
        str(dataset_dir),
        "--adapter-path",
        args.output_dir,
        "--batch-size",
        str(args.batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(args.learning_rate),
        "--grad-accumulation-steps",
        str(args.grad_accum),
    ]

    print(f"MLX dataset prepared: train={train_count}, valid={valid_count}")
    print(f"Running MLX LoRA training for {iters} iterations")

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "MLX training failed with exit code "
            f"{result.returncode}. If you see 'No safetensors found', switch --mlx_model "
            "to a repo containing model .safetensors files (for example "
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0)."
        )


def main() -> None:
    args = parse_args()
    backend = _resolve_backend(args.backend)

    if args.backend == "auto":
        print(f"Auto backend selected: {backend}")

    os.makedirs(args.output_dir, exist_ok=True)

    if backend == "torch":
        print(device_summary())
    else:
        print(f"Using MLX backend with model: {args.mlx_model}")

    cv_text = load_cv_text(args.cv_path)
    train_rows = _build_rows(cv_text)

    if backend == "torch":
        _run_torch_training(args, train_rows)
        print(f"Saved PyTorch LoRA adapter and tokenizer to: {args.output_dir}")
    else:
        _run_mlx_training(args, train_rows)
        print(f"Saved MLX LoRA adapter artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
