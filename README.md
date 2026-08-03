# TinyLlama CV Trainer

Author: [Franz Ayestaran](https://franz.ayestaran.dev)

This project fine-tunes `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on a user-submitted CV, then runs a chat loop for questions about work history.

## What it does

- Loads CV text from a file.
- Builds a small instruction dataset focused on work history.
- Fine-tunes TinyLlama with LoRA adapters (parameter-efficient tuning).
- Starts an interactive Q&A chat using the fine-tuned adapter.
- Provides a Streamlit web app for CV upload, training, and asking questions.
- Supports optional retrieval grounding to anchor answers to relevant CV snippets.
- Streams training logs with a progress bar in the web UI.
- Persists uploaded CV path and adapter metadata for each Streamlit session.
- Includes strict evidence mode that refuses answers without retrieved CV evidence.
- Auto-detects best PyTorch device:
  - `cuda` (NVIDIA GPU)
  - `mps` (Apple Silicon GPU)
  - `cpu` fallback

## Project layout

- `src/device.py`: Device auto-detection (`cuda` -> `mps` -> `cpu`)
- `src/data_prep.py`: CV parsing and training-example generation
- `src/train.py`: LoRA fine-tuning pipeline
- `src/chat.py`: Interactive question-answer loop
- `src/retrieval.py`: Lightweight retrieval for grounding prompts with CV snippets
- `app.py`: Streamlit web UI
- `data/sample_cv.txt`: Example CV input

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If you are using the system Python on macOS, `python3` is the recommended command for creating the environment and installing the requirements.

## Use your own CV

Place your CV in a plain text file, for example:

- `data/my_cv.txt`

Tip: Keep section headers like `WORK EXPERIENCE` and include role bullets for best results.

## Train on CV

```bash
python -m src.train --cv_path data/my_cv.txt --output_dir outputs/tinyllama-cv-lora
```

Optional arguments:

- `--model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `--epochs 4`
- `--batch_size 1`
- `--grad_accum 8`
- `--learning_rate 2e-4`
- `--max_length 512`

## Ask questions about work history

```bash
python -m src.chat --adapter_dir outputs/tinyllama-cv-lora
```

Retrieval-grounded mode (recommended):

```bash
python -m src.chat --adapter_dir outputs/tinyllama-cv-lora --use_retrieval --cv_path data/my_cv.txt --top_k 3
```

Example questions:

- `What companies has this person worked at?`
- `What was the most recent role?`
- `What ML achievements are listed?`
- `Walk me through the architecture of the LLM Training Dashboard — specifically how your interpretability stack interfaces with the training pipeline, and how telemetry is synchronised across MLX and CUDA backends.`

Type `exit` to quit.

## Web UI (Streamlit)

```bash
streamlit run app.py
```

In the app:

- Upload CV `.txt`
- Click **Train on CV**
- Ask questions in the right panel
- Optionally enable retrieval grounding and upload CV for context retrieval
- Enable **Strict evidence mode** to force evidence-backed responses only

## Notes

- First run downloads model weights from Hugging Face.
- Training quality depends on CV clarity and detail.
- Training example generation is section-aware and builds richer question/answer pairs from job blocks.
- This is a compact local fine-tune pipeline intended for personal experimentation.

