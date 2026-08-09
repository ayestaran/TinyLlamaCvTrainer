from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import streamlit as st
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import extract_work_snippets
from src.device import detect_torch_device, device_summary
from src.retrieval import format_grounding_context, retrieve_relevant_chunks


DEFAULT_ADAPTER_DIR = "outputs/tinyllama-cv-lora"
DEFAULT_MLX_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SESSIONS_DIR = Path("data/sessions")


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def is_mlx_installed() -> bool:
    return find_spec("mlx_lm") is not None


def mps_is_available() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def resolve_backend_mode(mode: str, mlx_available: bool) -> str:
    if mode == "auto":
        if is_apple_silicon() and mlx_available:
            return "mlx"
        return "torch"
    return mode


@st.cache_resource
def load_chat_model(adapter_dir: str):
    peft_config = PeftConfig.from_pretrained(adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(peft_config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@st.cache_resource
def load_mlx_chat_model(model_name: str, adapter_dir: str = ""):
    from mlx_lm import load

    adapter_path = None
    if adapter_dir:
        candidate = Path(adapter_dir) / "adapters.safetensors"
        if candidate.exists():
            adapter_path = adapter_dir

    model, tokenizer = load(model_name, adapter_path=adapter_path)
    return model, tokenizer


def generate_with_torch(model, tokenizer, prompt: str, device: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_with_mlx(model: Any, tokenizer: Any, prompt: str) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    first = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_tokens=180,
        sampler=make_sampler(temp=0.3, top_p=0.9),
        verbose=False,
    )
    if first.strip():
        return first.strip()

    # Retry once with a higher-temperature sampler if the first attempt returns only whitespace.
    second = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_tokens=220,
        sampler=make_sampler(temp=0.7, top_p=0.95),
        verbose=False,
    )
    return second.strip()


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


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


def get_or_create_session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:12]
    return st.session_state.session_id


def session_dir(session_id: str) -> Path:
    path = SESSIONS_DIR / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def metadata_path(session_id: str) -> Path:
    return session_dir(session_id) / "metadata.json"


def load_session_metadata(session_id: str) -> dict:
    path = metadata_path(session_id)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_session_metadata(session_id: str, payload: dict) -> None:
    path = metadata_path(session_id)
    existing = load_session_metadata(session_id)
    existing.update(payload)
    existing["updated_at"] = utc_now_iso()
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def save_uploaded_cv(session_id: str, file_bytes: bytes, original_name: str) -> Path:
    base = session_dir(session_id)
    cv_path = base / "uploaded_cv.txt"
    cv_path.write_bytes(file_bytes)
    save_session_metadata(
        session_id,
        {
            "cv_path": str(cv_path),
            "cv_original_name": original_name,
            "cv_saved_at": utc_now_iso(),
        },
    )
    return cv_path


def clear_current_session(session_id: str) -> None:
    path = session_dir(session_id)
    if path.exists():
        shutil.rmtree(path)

    st.session_state.pop("chat_history", None)
    st.session_state.pop("chat_adapter", None)


def train_from_cv_streaming(
    cv_path: str,
    output_dir: str,
    backend: str,
    model_name: str,
    mlx_model: str,
    epochs: int,
    learning_rate: float,
    progress_bar,
    log_placeholder,
) -> tuple[bool, str]:
    cmd = [
        os.sys.executable,
        "-u",
        "-m",
        "src.train",
        "--cv_path",
        cv_path,
        "--backend",
        backend,
        "--output_dir",
        output_dir,
        "--epochs",
        str(epochs),
        "--learning_rate",
        str(learning_rate),
    ]
    if backend == "torch":
        cmd.extend(["--model_name", model_name])
    else:
        cmd.extend(["--mlx_model", mlx_model])

    logs: list[str] = []
    progress_bar.progress(0.01, text="Starting training process...")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except Exception as exc:
        return False, f"Training process failed to start: {exc}"

    max_log_lines = 300
    epoch_progress = 0.0

    if process.stdout is not None:
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            if not line:
                continue

            logs.append(line)
            if len(logs) > max_log_lines:
                logs = logs[-max_log_lines:]

            # Hugging Face Trainer logs often include patterns like: 'epoch': 1.5
            if "'epoch':" in line or '"epoch":' in line:
                match = re.search(r"['\"]epoch['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)", line)
                try:
                    epoch_val = float(match.group(1)) if match else 0.0
                    epoch_progress = max(epoch_progress, min(epoch_val / max(epochs, 1), 0.98))
                except Exception:
                    pass

            progress_bar.progress(max(0.02, epoch_progress), text="Training in progress...")
            log_placeholder.text_area("Training log (live)", "\n".join(logs), height=260)

    return_code = process.wait()

    full_log = "\n".join(logs).strip() if logs else "No training logs captured."

    if return_code != 0:
        progress_bar.progress(1.0, text="Training failed")
        return False, full_log

    progress_bar.progress(1.0, text="Training completed")
    return True, full_log


def main() -> None:
    st.set_page_config(page_title="TinyLlama CV Trainer", layout="wide")
    session_id = get_or_create_session_id()
    metadata = load_session_metadata(session_id)

    st.title("TinyLlama CV Trainer + Work History Q&A")
    st.markdown(
        "Architecture & Development by [Franz Ayestaran](https://franz.ayestaran.dev/) / Enhanced Pair Programming with OpenAI GPT. Available to download from [GitHub](https://github.com/ayestaran/TinyLlamaCvTrainer)",
        unsafe_allow_html=False,
    )
    st.caption(device_summary())
    st.caption(f"Session ID: {session_id}")

    unified_apple_backend_mode = ""
    unified_apple_backend = ""
    mlx_available = is_mlx_installed()
    if is_apple_silicon():
        saved_backend = metadata.get("apple_backend_mode", "")
        if saved_backend in {"auto", "torch", "mlx"}:
            default_backend = saved_backend
        else:
            default_backend = "auto"

        label_map = {"auto": "Auto", "torch": "Torch (MPS)", "mlx": "MLX"}
        default_label = label_map[default_backend]
        selected_label = st.segmented_control(
            "Apple silicon backend",
            options=["Auto", "Torch (MPS)", "MLX"],
            default=default_label,
            help="Single switch applied to both training and chat backends.",
        )
        reverse_label_map = {v: k for k, v in label_map.items()}
        unified_apple_backend_mode = reverse_label_map[selected_label]
        unified_apple_backend = resolve_backend_mode(unified_apple_backend_mode, mlx_available)

        save_session_metadata(session_id, {"apple_backend_mode": unified_apple_backend_mode})

        st.caption(
            "Runtime status: "
            f"MPS={'available' if mps_is_available() else 'unavailable'}, "
            f"MLX={'installed' if mlx_available else 'not installed'}"
        )
        if unified_apple_backend_mode == "auto":
            st.caption(f"Auto resolved backend: {unified_apple_backend}")
        if unified_apple_backend == "mlx" and not mlx_available:
            st.warning("MLX is selected but mlx-lm is not installed. Install requirements or switch to Torch (MPS).")

    clear_col, _ = st.columns([1, 5])
    with clear_col:
        clear_clicked = st.button("Clear Session")
    if clear_clicked:
        clear_current_session(session_id)
        st.success("Current session metadata and chat history were cleared.")
        st.rerun()

    left, right = st.columns(2)

    with left:
        st.subheader("1) Upload CV and train")
        uploaded = st.file_uploader("Upload CV (.txt)", type=["txt"])
        if unified_apple_backend_mode:
            train_backend_mode = unified_apple_backend_mode
            train_backend = unified_apple_backend
            if train_backend_mode == "auto":
                st.caption(f"Training backend: auto -> {train_backend}")
            else:
                st.caption(f"Training backend: {train_backend}")
        else:
            train_backend_mode = st.selectbox(
                "Training backend",
                options=["auto", "torch", "mlx"],
                index=["auto", "torch", "mlx"].index(metadata.get("training_backend", "auto"))
                if metadata.get("training_backend", "auto") in {"auto", "torch", "mlx"}
                else 0,
            )
            train_backend = resolve_backend_mode(train_backend_mode, mlx_available)
            if train_backend_mode == "auto":
                st.caption(f"Resolved training backend: {train_backend}")
        default_model_name = metadata.get("model_name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        model_name = st.text_input("Torch model name", value=default_model_name)
        default_mlx_model = metadata.get("mlx_model", DEFAULT_MLX_MODEL)
        train_mlx_model = st.text_input("MLX model id/path", value=default_mlx_model, key="train_mlx_model")
        if train_backend == "mlx":
            st.caption("MLX training writes adapters.safetensors under the selected output directory.")
        default_output_dir = metadata.get("adapter_dir", DEFAULT_ADAPTER_DIR)
        output_dir = st.text_input("Adapter output directory", value=default_output_dir)
        epochs = st.slider("Epochs", min_value=1, max_value=8, value=4)
        learning_rate = st.select_slider(
            "Learning rate",
            options=["5e-5", "1e-4", "2e-4", "3e-4"],
            value="2e-4",
        )

        train_clicked = st.button("Train on CV", type="primary")

        if train_clicked:
            if uploaded is None:
                st.error("Please upload a CV text file first.")
            elif train_backend == "mlx" and not mlx_available:
                st.error("Cannot start MLX training because mlx-lm is not installed in this environment.")
            else:
                user_cv_path = save_uploaded_cv(session_id, uploaded.getvalue(), uploaded.name)

                progress_bar = st.progress(0)
                log_placeholder = st.empty()

                ok, message = train_from_cv_streaming(
                    cv_path=str(user_cv_path),
                    output_dir=output_dir,
                    backend=train_backend,
                    model_name=model_name,
                    mlx_model=train_mlx_model,
                    epochs=epochs,
                    learning_rate=float(learning_rate),
                    progress_bar=progress_bar,
                    log_placeholder=log_placeholder,
                )

                if ok:
                    save_session_metadata(
                        session_id,
                        {
                            "adapter_dir": output_dir,
                            "training_backend": train_backend_mode,
                            "model_name": model_name,
                            "mlx_model": train_mlx_model,
                            "last_training": {
                                "epochs": epochs,
                                "learning_rate": learning_rate,
                                "status": "success",
                                "finished_at": utc_now_iso(),
                            },
                        },
                    )
                    st.success("Training completed.")
                    st.text_area("Training log", message, height=220)
                else:
                    save_session_metadata(
                        session_id,
                        {
                            "adapter_dir": output_dir,
                            "training_backend": train_backend_mode,
                            "model_name": model_name,
                            "mlx_model": train_mlx_model,
                            "last_training": {
                                "epochs": epochs,
                                "learning_rate": learning_rate,
                                "status": "failed",
                                "finished_at": utc_now_iso(),
                            },
                        },
                    )
                    st.error("Training failed.")
                    st.text_area("Training error log", message, height=240)

        if metadata:
            with st.expander("Session metadata"):
                st.json(metadata)

    with right:
        st.subheader("2) Ask questions about work history")
        if unified_apple_backend_mode:
            backend_mode = unified_apple_backend_mode
            backend = unified_apple_backend
            if backend_mode == "auto":
                st.caption(f"Inference backend: auto -> {backend}")
            else:
                st.caption(f"Inference backend: {backend}")
        else:
            backend_mode = st.selectbox(
                "Inference backend",
                options=["auto", "torch", "mlx"],
                index=["auto", "torch", "mlx"].index(metadata.get("chat_backend", "auto"))
                if metadata.get("chat_backend", "auto") in {"auto", "torch", "mlx"}
                else 0,
            )
            backend = resolve_backend_mode(backend_mode, mlx_available)
            if backend_mode == "auto":
                st.caption(f"Resolved inference backend: {backend}")
        adapter_default = metadata.get("adapter_dir", DEFAULT_ADAPTER_DIR)
        adapter_dir = st.text_input("Adapter directory", value=adapter_default, key="chat_adapter")
        mlx_model = st.text_input("MLX model id/path", value=metadata.get("mlx_model", DEFAULT_MLX_MODEL))
        if backend == "mlx":
            st.info("MLX mode uses the selected MLX model and will apply MLX adapters from adapter directory when available.")
        use_retrieval = st.checkbox("Use retrieval grounding", value=True)
        strict_evidence_mode = st.checkbox("Strict evidence mode (refuse without retrieved evidence)", value=False)
        top_k = st.slider("Retrieved snippets", min_value=1, max_value=6, value=3)

        cv_for_retrieval = st.file_uploader("Optional CV for grounding (.txt)", type=["txt"], key="retrieval_cv")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        question = st.text_input("Ask a question", placeholder="What was the most recent role?")
        ask_clicked = st.button("Ask")

        if ask_clicked:
            if not question.strip():
                st.warning("Enter a question first.")
            elif backend == "mlx" and not mlx_available:
                st.error("Cannot use MLX chat because mlx-lm is not installed in this environment.")
            else:
                if backend == "torch" and not Path(adapter_dir).exists():
                    st.error("Adapter directory not found. Train first or update the adapter path.")
                else:
                    save_session_metadata(
                        session_id,
                        {
                            "adapter_dir": adapter_dir,
                            "chat_backend": backend_mode,
                            "mlx_model": mlx_model,
                        },
                    )
                    current_metadata = load_session_metadata(session_id)

                    if backend == "torch":
                        with st.spinner("Loading PyTorch adapter model..."):
                            model, tokenizer = load_chat_model(adapter_dir)

                        device = detect_torch_device()
                        model.to(device)
                        model.eval()
                    else:
                        try:
                            with st.spinner("Loading MLX model..."):
                                model, tokenizer = load_mlx_chat_model(mlx_model, adapter_dir=adapter_dir)
                        except Exception as exc:
                            st.error(f"Failed to load MLX model: {exc}")
                            st.stop()

                    grounding_context = ""
                    retrieved_hits: list[str] = []
                    retrieval_cv_bytes = cv_for_retrieval.getvalue() if cv_for_retrieval is not None else None
                    retrieval_source = ""

                    if retrieval_cv_bytes is not None:
                        retrieval_source = "upload"
                        cv_text = retrieval_cv_bytes.decode("utf-8", errors="ignore")
                    elif current_metadata.get("cv_path") and Path(str(current_metadata["cv_path"])).exists():
                        retrieval_source = "session_saved"
                        cv_text = Path(str(current_metadata["cv_path"])).read_text(encoding="utf-8")
                    else:
                        cv_text = ""

                    if use_retrieval and cv_for_retrieval is not None:
                        snippets = extract_work_snippets(cv_text)
                        retrieved_hits = retrieve_relevant_chunks(question, snippets, top_k=top_k)
                        grounding_context = format_grounding_context(retrieved_hits)
                    elif use_retrieval and cv_text:
                        snippets = extract_work_snippets(cv_text)
                        retrieved_hits = retrieve_relevant_chunks(question, snippets, top_k=top_k)
                        grounding_context = format_grounding_context(retrieved_hits)

                    if strict_evidence_mode and (not use_retrieval or not retrieved_hits):
                        refusal = (
                            "I cannot answer in strict evidence mode because no retrieved CV evidence was found "
                            "for this question."
                        )
                        st.session_state.chat_history.append((question, refusal, grounding_context))
                        if not use_retrieval:
                            st.warning("Strict mode requires retrieval grounding to be enabled.")
                        elif not cv_text:
                            st.warning("Strict mode could not retrieve evidence because no CV context was available.")
                    else:
                        if use_retrieval and retrieval_source:
                            save_session_metadata(
                                session_id,
                                {
                                    "retrieval": {
                                        "enabled": True,
                                        "source": retrieval_source,
                                        "top_k": top_k,
                                    }
                                },
                            )

                        if backend == "torch":
                            prompt = build_prompt(question, grounding_context)
                        else:
                            prompt = build_mlx_prompt(tokenizer, question, grounding_context)
                        if backend == "torch":
                            answer = generate_with_torch(model, tokenizer, prompt, device)
                        else:
                            answer = generate_with_mlx(model, tokenizer, prompt)

                        if backend == "mlx" and not answer:
                            answer = (
                                "I could not generate a response with MLX for this prompt. "
                                "Try asking a shorter question, disabling strict evidence mode, "
                                "or switching to Torch (MPS)."
                            )

                        st.session_state.chat_history.append((question, answer, grounding_context))

        for q, a, ctx in reversed(st.session_state.chat_history):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Assistant:** {a}")
            if ctx:
                with st.expander("Retrieved grounding context"):
                    st.text(ctx)


if __name__ == "__main__":
    main()
