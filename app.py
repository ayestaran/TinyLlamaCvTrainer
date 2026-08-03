from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import extract_work_snippets
from src.device import detect_torch_device, device_summary
from src.retrieval import format_grounding_context, retrieve_relevant_chunks


DEFAULT_ADAPTER_DIR = "outputs/tinyllama-cv-lora"
SESSIONS_DIR = Path("data/sessions")


@st.cache_resource
def load_chat_model(adapter_dir: str):
    peft_config = PeftConfig.from_pretrained(adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(peft_config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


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
    existing["updated_at"] = datetime.utcnow().isoformat() + "Z"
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
            "cv_saved_at": datetime.utcnow().isoformat() + "Z",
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
    epochs: int,
    learning_rate: float,
    progress_bar,
    log_placeholder,
) -> tuple[bool, str]:
    cmd = [
        "python",
        "-u",
        "-m",
        "src.train",
        "--cv_path",
        cv_path,
        "--output_dir",
        output_dir,
        "--epochs",
        str(epochs),
        "--learning_rate",
        str(learning_rate),
    ]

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
    st.caption(device_summary())
    st.caption(f"Session ID: {session_id}")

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
            else:
                user_cv_path = save_uploaded_cv(session_id, uploaded.getvalue(), uploaded.name)

                progress_bar = st.progress(0)
                log_placeholder = st.empty()

                ok, message = train_from_cv_streaming(
                    cv_path=str(user_cv_path),
                    output_dir=output_dir,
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
                            "last_training": {
                                "epochs": epochs,
                                "learning_rate": learning_rate,
                                "status": "success",
                                "finished_at": datetime.utcnow().isoformat() + "Z",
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
                            "last_training": {
                                "epochs": epochs,
                                "learning_rate": learning_rate,
                                "status": "failed",
                                "finished_at": datetime.utcnow().isoformat() + "Z",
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
        adapter_default = metadata.get("adapter_dir", DEFAULT_ADAPTER_DIR)
        adapter_dir = st.text_input("Adapter directory", value=adapter_default, key="chat_adapter")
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
            else:
                if not Path(adapter_dir).exists():
                    st.error("Adapter directory not found. Train first or update the adapter path.")
                else:
                    save_session_metadata(session_id, {"adapter_dir": adapter_dir})
                    current_metadata = load_session_metadata(session_id)

                    with st.spinner("Loading model..."):
                        model, tokenizer = load_chat_model(adapter_dir)

                    device = detect_torch_device()
                    model.to(device)
                    model.eval()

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

                        prompt = build_prompt(question, grounding_context)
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
                        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

                        st.session_state.chat_history.append((question, answer, grounding_context))

        for q, a, ctx in reversed(st.session_state.chat_history):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Assistant:** {a}")
            if ctx:
                with st.expander("Retrieved grounding context"):
                    st.text(ctx)


if __name__ == "__main__":
    main()
