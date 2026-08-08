from __future__ import annotations

import argparse
import platform
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import extract_work_snippets, load_cv_text
from src.device import detect_torch_device, device_summary
from src.retrieval import format_grounding_context, retrieve_relevant_chunks


DEFAULT_MLX_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with TinyLlama fine-tuned on CV work history")
    parser.add_argument("--adapter_dir", type=str, default="outputs/tinyllama-cv-lora")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    parser.add_argument(
        "--mlx_model",
        type=str,
        default=DEFAULT_MLX_MODEL,
        help="MLX model id/path used when --backend mlx",
    )
    parser.add_argument("--max_new_tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--cv_path", type=str, default="", help="Optional CV text path for retrieval grounding")
    parser.add_argument("--use_retrieval", action="store_true", help="Enable retrieval-grounded prompts")
    parser.add_argument("--top_k", type=int, default=3, help="Number of CV snippets to ground each answer")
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


def build_prompt(question: str, grounding_context: str = "") -> str:
    system = (
        "You answer questions about the candidate's work history from the CV fine-tuning data. "
        "Do not invent facts. If a detail is missing, say it is not available in the CV."
    )
    if grounding_context:
        user_block = (
            "Use the following retrieved CV context to answer.\n"
            f"{grounding_context}\n\n"
            f"Question: {question}"
        )
    else:
        user_block = question
    return f"<|system|>\n{system}\n<|user|>\n{user_block}\n<|assistant|>\n"


def build_mlx_prompt(tokenizer: Any, question: str, grounding_context: str = "") -> str:
    system = (
        "You answer questions about the candidate's work history from the CV fine-tuning data. "
        "Do not invent facts. If a detail is missing, say it is not available in the CV."
    )
    if grounding_context:
        user_block = (
            "Use the following retrieved CV context to answer.\n"
            f"{grounding_context}\n\n"
            f"Question: {question}"
        )
    else:
        user_block = question

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_block},
    ]
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    except Exception:
        return build_prompt(question, grounding_context)


def load_torch_model(adapter_dir: str):
    peft_config = PeftConfig.from_pretrained(adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(peft_config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def load_mlx_model(model_name: str, adapter_dir: str = "") -> tuple[Any, Any]:
    try:
        from mlx_lm import load
    except ImportError as exc:
        raise RuntimeError(
            "MLX backend requested but mlx-lm is not installed. Install dependencies from requirements.txt."
        ) from exc

    adapter_path = None
    if adapter_dir:
        candidate = Path(adapter_dir) / "adapters.safetensors"
        if candidate.exists():
            adapter_path = adapter_dir
        else:
            print(f"Warning: no MLX adapter found at {candidate}. Continuing with base model only.")

    model, tokenizer = load(model_name, adapter_path=adapter_path)
    return model, tokenizer


def generate_with_mlx(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    first = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_tokens=max_new_tokens,
        sampler=make_sampler(temp=temperature, top_p=0.9),
        verbose=False,
    )
    if first.strip():
        return first.strip()

    second = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_tokens=max(max_new_tokens, 220),
        sampler=make_sampler(temp=max(temperature, 0.7), top_p=0.95),
        verbose=False,
    )
    return second.strip()


def main() -> None:
    args = parse_args()
    backend = _resolve_backend(args.backend)

    if args.backend == "auto":
        print(f"Auto backend selected: {backend}")

    if backend == "torch":
        print(device_summary())
        device = detect_torch_device()
    else:
        print(f"Using MLX backend with model: {args.mlx_model}")
        device = "mlx"

    retrieval_chunks: list[str] = []
    if args.use_retrieval and args.cv_path:
        cv_text = load_cv_text(args.cv_path)
        retrieval_chunks = extract_work_snippets(cv_text)
        print(f"Loaded {len(retrieval_chunks)} retrieval snippets from CV.")
    elif args.use_retrieval:
        print("Retrieval requested but no --cv_path provided, continuing without retrieval.")

    if backend == "torch":
        model, tokenizer = load_torch_model(args.adapter_dir)
        model.to(device)
        model.eval()
    else:
        model, tokenizer = load_mlx_model(args.mlx_model, adapter_dir=args.adapter_dir)

    print("Type your question about work history. Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        grounding_context = ""
        if args.use_retrieval and retrieval_chunks:
            matched = retrieve_relevant_chunks(question, retrieval_chunks, top_k=args.top_k)
            grounding_context = format_grounding_context(matched)

        if backend == "torch":
            prompt = build_prompt(question, grounding_context=grounding_context)
        else:
            prompt = build_mlx_prompt(tokenizer, question, grounding_context=grounding_context)
        if backend == "torch":
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        else:
            answer = generate_with_mlx(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )

        if backend == "mlx" and not answer:
            answer = (
                "I could not generate a response with MLX for this prompt. "
                "Try a shorter question, increasing temperature, or using --backend torch."
            )

        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
