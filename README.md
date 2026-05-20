# PicoGPT

A ~10M parameter character-level GPT language model built from scratch in PyTorch.
Every component is hand-written — no HuggingFace, no `nn.Transformer`, no shortcuts.
The goal is to understand how a modern language model actually works.

Trained on the [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset (~1MB).
Runs on Apple Silicon (MPS) or CPU.

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.11+ | Pinned via `.python-version` |
| [uv](https://docs.astral.sh/uv/) | latest | Package + venv manager |
| Apple Silicon | M1+ recommended | MPS backend; CPU works but ~3× slower |

---

## Getting started

**1. Clone and install dependencies**

```bash
git clone <repo-url>
cd pico-lm
uv sync
```

This creates `.venv/` and installs all pinned dependencies from `uv.lock`.

**2. Download the training dataset**

`input.txt` is gitignored (1MB of text). Download it once:

```bash
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**3. Start the notebook**

```bash
uv run jupyter lab
```

Open `pico_lm.ipynb` and run all cells top to bottom.
The notebook walks through all 8 steps — tokenizer → data loader → attention → training → inference.
Training takes roughly 5–10 minutes on an M4.

**4. Run the chat UI (after training)**

```bash
uv run python app.py
```

Opens a Gradio chat interface at http://localhost:7860.
The model must have been trained and saved first (the notebook's `Save & Load` cells produce `pico_lm.safetensors`).

---

## Project structure

```
pico-lm/
├── pico_lm.ipynb        # Main notebook — all 8 learning steps
├── app.py               # Gradio chat interface
├── pyproject.toml       # Project metadata and dependencies (uv)
├── uv.lock              # Pinned lockfile — do not edit manually
├── .python-version      # Python version pin (3.11.x)
├── .gitignore
│
├── input.txt            # Tiny Shakespeare dataset (gitignored — download separately)
└── pico_lm.safetensors  # Trained weights (gitignored — produced by notebook)
```

---

## Notebook walkthrough

| Step | Cells | What it does |
|------|-------|--------------|
| 1 — Tokenizer | c03–c04 | Builds character → integer mappings; `encode` / `decode` |
| 2 — Data loader | c06–c07 | Creates train/val splits; `get_batch` for next-token prediction |
| 3 — Single-head attention | c09–c10 | Q/K/V projection, causal mask, softmax, visualisation |
| 4 — Multi-head attention | c12 | N parallel heads concatenated and projected back |
| 5 — Transformer block | c14 | Pre-LayerNorm + attention + FFN + residual connections |
| 6 — Full model | c16–c17 | `PicoGPT` class, weight tying, parameter count sanity check |
| 7 — Training | c19–c21 | AdamW, cosine LR schedule, gradient clipping, 5000 steps |
| 8 — Inference | c22–c26 | Temperature sampling, top-k, prompted generation examples |
| Save / Load | c27–c29 | SafeTensors save and load (with weight-tying restore) |

---

## Training results

Stopped at step 1750 due to thermal throttling on MacBook Air (no fan).

| Step | Train loss | Val loss | Speed |
|------|-----------|---------|-------|
| 0 | 4.27 | 4.26 | — |
| 250 | 2.21 | 2.25 | 10k tok/s |
| 500 | 1.77 | 1.91 | 10k tok/s |
| 750 | 1.55 | 1.74 | 10k tok/s |
| 1000 | 1.43 | 1.64 | 11k tok/s |
| 1250 | 1.35 | 1.58 | 2k tok/s (throttled) |
| 1500 | 1.29 | 1.53 | 3k tok/s |
| 1750 | 1.24 | 1.52 | 3k tok/s |

A fully trained run (5000 steps) is expected to reach ~1.48 val loss.

---

## Dependencies

Managed with `uv`. Core packages:

| Package | Purpose |
|---------|---------|
| `torch 2.12` | Model, autograd, MPS backend |
| `jupyterlab 4.5` | Interactive notebook |
| `gradio 6.14` | Chat UI |
| `safetensors 0.7` | Secure model serialisation |
| `matplotlib 3.10` | Loss curves, attention visualisation |

Add a package: `uv add <package>`. This updates both `pyproject.toml` and `uv.lock`.

---

## Tips

- **Thermal throttling**: MacBook Air (no fan) will throttle around step 1000–1250. Running in a cool environment or propping the laptop near a fan helps. A Mac Mini or Mac Studio sustains full MPS throughput.
- **Resuming training**: The notebook does not checkpoint mid-run. To resume, re-run steps 1–6 to rebuild the model, load weights from `pico_lm.safetensors` (cell c29), then continue the training loop from the next step.
- **Faster iteration**: Reduce `max_iters` to 500 and `batch_size` to 32 for a quick experiment loop.
