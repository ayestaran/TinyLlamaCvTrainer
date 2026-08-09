# TinyLlama CV Trainer

## Architecture & Development by [Franz Ayestaran](https://franz.ayestaran.dev/) / Enhanced Pair Programming with OpenAI GPT, available to download from [GitHub](https://github.com/ayestaran/TinyLlamaCvTrainer)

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
- Uses recency-aware retrieval fallback for questions like "most recent role".
- Auto-detects best PyTorch device:
  - `cuda` (NVIDIA GPU)
  - `mps` (Apple Silicon GPU)
  - `cpu` fallback
- Supports optional MLX backend for both training and chat/inference.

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

## Train on CV (auto backend)

```bash
python -m src.train --cv_path data/my_cv.txt --output_dir outputs/tinyllama-cv-lora
```

`--backend` defaults to `auto`:

- On Apple Silicon, `auto` selects `mlx` when `mlx-lm` is installed.
- Otherwise, `auto` selects `torch` (which then uses MPS on Apple Silicon if available).

Use explicit backends when needed:

- `--backend torch` to force PyTorch/MPS
- `--backend mlx` to force MLX

Optional arguments:

- `--model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `--epochs 4`
- `--batch_size 1`
- `--grad_accum 8`
- `--learning_rate 2e-4`
- `--max_length 512`

## Train on CV (MLX backend)

```bash
python -m src.train --backend mlx --cv_path data/my_cv.txt --mlx_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output_dir outputs/tinyllama-cv-mlx-lora
```

Notes for MLX training:

- MLX training writes adapter artifacts like `adapters.safetensors` and `adapter_config.json` under `--output_dir`.
- The script auto-builds `train.jsonl` and `valid.jsonl` in `outputs/.../mlx_dataset` from your CV-derived instruction pairs.

## Ask questions about work history

```bash
python -m src.chat --adapter_dir outputs/tinyllama-cv-lora
```

`src.chat` also defaults to `--backend auto` with the same Apple Silicon behavior.

Retrieval-grounded mode (recommended):

```bash
python -m src.chat --adapter_dir outputs/tinyllama-cv-lora --use_retrieval --cv_path data/my_cv.txt --top_k 3
```

MLX backend mode:

```bash
python -m src.chat --backend mlx --adapter_dir outputs/tinyllama-cv-mlx-lora --mlx_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --use_retrieval --cv_path data/my_cv.txt --top_k 3
```

Notes for MLX mode:

- Install MLX dependencies from `requirements.txt` on macOS.
- If `adapters.safetensors` exists in `--adapter_dir`, MLX chat automatically loads those adapters.
- PyTorch PEFT adapter directories are not compatible with MLX adapters.
- MLX chat uses tokenizer chat templates and a retry fallback to reduce empty responses.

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
- On Apple Silicon, use the single **Apple silicon backend** switch (`Auto`, `Torch (MPS)`, or `MLX`) to control both training and chat backends
- On other platforms, choose training backend (`auto`, `torch`, or `mlx`) in the training panel
- Click **Train on CV**
- Ask questions in the right panel
- On other platforms, choose inference backend (`auto`, `torch`, or `mlx`) in the chat panel
- Optionally enable retrieval grounding and upload CV for context retrieval
- Enable **Strict evidence mode** to force evidence-backed responses only

## Notes

- First run downloads model weights from Hugging Face.
- Training quality depends on CV clarity and detail.
- Training example generation is section-aware and builds richer question/answer pairs from job blocks.
- This is a compact local fine-tune pipeline intended for personal experimentation.
- `src.train` now supports both `torch` and `mlx` backends.

## MLX troubleshooting

- **Error:** `No safetensors found`
  - Cause: selected `--mlx_model` repo does not contain model `.safetensors` files.
  - Fix: use a safetensors-backed model id, for example:
    - `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

- **Symptom:** MLX "Ask" returns empty output
  - Try shorter prompts and keep retrieval grounding enabled.
  - If needed, switch backend to `torch` (MPS on Apple Silicon) for chat.

- **Symptom:** No retrieval context for "most recent role"
  - Ensure CV text includes dates/years and work headers.
  - The app now includes a recency fallback that prefers `present/current` and latest years.

## Recommended defaults for M1/M2

If you are on Apple Silicon and want the shortest reliable path:

1. Train with MLX:

```bash
python -m src.train --backend mlx --cv_path data/my_cv.txt --mlx_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output_dir outputs/tinyllama-cv-mlx-lora
```

2. Ask with MLX:

```bash
python -m src.chat --backend mlx --adapter_dir outputs/tinyllama-cv-mlx-lora --mlx_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --use_retrieval --cv_path data/my_cv.txt --top_k 3
```

If you want maximum compatibility, use Torch (MPS) for chat:

```bash
python -m src.chat --backend torch --adapter_dir outputs/tinyllama-cv-lora --use_retrieval --cv_path data/my_cv.txt --top_k 3
```

