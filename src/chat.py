from __future__ import annotations

import argparse

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import extract_work_snippets, load_cv_text
from src.device import detect_torch_device, device_summary
from src.retrieval import format_grounding_context, retrieve_relevant_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with TinyLlama fine-tuned on CV work history")
    parser.add_argument("--adapter_dir", type=str, default="outputs/tinyllama-cv-lora")
    parser.add_argument("--max_new_tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--cv_path", type=str, default="", help="Optional CV text path for retrieval grounding")
    parser.add_argument("--use_retrieval", action="store_true", help="Enable retrieval-grounded prompts")
    parser.add_argument("--top_k", type=int, default=3, help="Number of CV snippets to ground each answer")
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()

    print(device_summary())
    device = detect_torch_device()

    retrieval_chunks: list[str] = []
    if args.use_retrieval and args.cv_path:
        cv_text = load_cv_text(args.cv_path)
        retrieval_chunks = extract_work_snippets(cv_text)
        print(f"Loaded {len(retrieval_chunks)} retrieval snippets from CV.")
    elif args.use_retrieval:
        print("Retrieval requested but no --cv_path provided, continuing without retrieval.")

    peft_config = PeftConfig.from_pretrained(args.adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(peft_config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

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

        prompt = build_prompt(question, grounding_context=grounding_context)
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
        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
