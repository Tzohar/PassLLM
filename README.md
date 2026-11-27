# PassLLM: AI-Based Targeted Password Guessing (Inference Engine)
[![Paper](https://img.shields.io/badge/USENIX%20Security-2025-blue)](https://www.usenix.org/conference/usenixsecurity25/presentation/zou-yunkai)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tzohar/PassLLM/blob/refactor-inference-only/PassLLM_Demo.ipynb)
[![Email](https://img.shields.io/badge/Email-PassLLM%40proton.me-blue?style=flat&logo=protonmail&logoColor=white)](mailto:passllm@proton.me)

## About The Project
**PassLLM is a high-accuracy targeted password guessing framework**, [outperforming prior models by 15% to 45%](https://www.usenix.org/conference/usenixsecurity25/presentation/zou-yunkai) in most scenarios. It uses Personally Identifiable Information (PII) — such as *names, birthdays, phone numbers, emails, and previous passwords* — to predict the specific passwords a target is most likely to use.

This branch contains the **high-speed inference-only engine** and **Gradio WebUI**.

 <img src="https://github.com/user-attachments/assets/00cafb1e-1c28-4c50-9e12-9e00ad33a32f" alt="PassLLM Demo" width="52%">

## Key Optimizations & Capabilities

* **GPU-Vectorized Dynamic Beam Search:** All beam states, scores, KV-cache indexing, and character-length constraints run as contiguous GPU tensors with `torch.inference_mode()` and `SDPA` FlashAttention.
* **Zero-Overhead Merged LoRA:** Automatically folds LoRA adapter weights directly into the base linear layers at load time when running in BF16/FP16.
* **Disk-Cached Vocabulary Constraints:** Pre-computes and caches ASCII character-length and per-category bias metadata to `models/vocab_cache/` for instant startup.
* **Automatic Hardware Detection:** Automatically selects the optimal backend and precision for your GPU — NVIDIA CUDA (`BF16` on SM 8.0+, native `FP16` on T4/RTX 20xx, auto 4-bit quantization when free VRAM `< 10 GB`), AMD ROCm (Linux/WSL), AMD DirectML (Windows), Apple Silicon (`MPS`), or CPU.
* **Warm-VRAM Gradio WebUI:** Keeps the model loaded in VRAM between runs, streams real-time progress with a live loading bar, and halts GPU work immediately on Stop or client disconnect.

## Quick Start

> **Tip:** You can run PassLLM instantly on a free GPU without any local setup using our [Google Colab Demo](https://colab.research.google.com/github/Tzohar/PassLLM/blob/refactor-inference-only/PassLLM_Demo.ipynb).

### 1. Installation
* **Python:** 3.10+
* **Hardware:** Works automatically on NVIDIA (CUDA), AMD (ROCm on Linux/WSL or DirectML on Windows), Apple Silicon (MPS), or CPU.

```bash
# 1. Clone the repository
git clone -b refactor-inference-only https://github.com/Tzohar/PassLLM.git
cd PassLLM

# 2. Run the automatic hardware-aware installer
python install.py
```

*(You can preview what `install.py` detects before installing with `python install.py --dry-run`.)*

### 2. Download Pre-Trained Weights
Download the [trained LoRA weights](https://github.com/Tzohar/PassLLM/releases/download/v1.3.0/PassLLM-Qwen3-4B-v1.0.pth) (~126 MB) into `models/PassLLM_LoRA_Weights.pth`:

```bash
curl -L https://github.com/Tzohar/PassLLM/releases/download/v1.3.0/PassLLM-Qwen3-4B-v1.0.pth -o models/PassLLM_LoRA_Weights.pth
```

### 3. Run Password Guessing

#### Option A: Gradio WebUI (Recommended)
1. **Launch the Interface:**
   ```bash
   python webui.py
   ```
2. **Generate:**
   * Open the local URL shown in your terminal (e.g., `http://127.0.0.1:7860`).
   * Select your `.pth` weights from **📚 LoRA Adapter Weights** and click **⚡ Load into VRAM** (or click **🔮 Generate** to auto-load).
   * Fill in the target's PII fields and click **🔮 Generate** to stream ranked candidates in real time.

#### Option B: Command Line (CLI)
Best for automation, scripting, or headless servers.

1. **Create or Edit `target.jsonl`:**
   ```json
   {
     "name": "Johan P.",
     "birth_year": "1966",
     "email": "johan66@gmail.com",
     "sister_pw": "Johan123"
   }
   ```
2. **Run the Engine:**
   ```bash
   python app.py --file target.jsonl --fast
   ```

**CLI Flags:**
* `--file`: Path to your target PII JSON file (required).
* `--weights`: Optional path to a specific `.pth` adapter file (defaults to `models/PassLLM_LoRA_Weights.pth`).
* `--superfast`: Schedule `[10, 20, 30]` — fastest mode for quick testing.
* `--fast`: Schedule `[30, 50, 70]` — fast search with strong accuracy.
* *(default)*: Schedule `[50, 100, 150]` — standard balanced search.
* `--deep`: Schedule `[100, 200, 300]` — deep search for high-VRAM GPUs.
* `--superdeep`: Schedule `[200, 300, 500]` — maximum coverage.

> **Tip:** All generation parameters (`MIN_PASSWORD_LENGTH`, `MAX_PASSWORD_LENGTH`, `INFERENCE_BATCH_SIZE`, `EPSILON_END_PROB`, `INFERENCE_NUM_RUNS`, vocabulary biases, etc.) can be tuned directly in the WebUI or in `src/config.py`.

## Results & Demo

`{"name": "Marcus Thorne", "birth_year": "1976", "username": "mthorne88", "country": "Canada"}`:

```text
$ python app.py --file target.jsonl --superfast

--- TOP GUESSES ---
CONFIDENCE   | PASSWORD
----------------------------------
 64.91%      | mthorne88 (-4.3219 log)
 61.88%      | thorne88 (-4.7997 log)
 56.99%      | thorne76 (-5.6223 log)
 54.22%      | marcus88 (-6.1213 log)
 53.79%      | thorne1976 (-6.2004 log)
 53.57%      | marcus123 (-6.2422 log)
 53.01%      | Thorne88 (-6.3462 log)
... (461 candidates saved to results/guesses_Marcus_Thorne.json)
```

## Disclaimer

**Please read this section carefully before using.**

* **Unofficial Implementation:** This repository is an independent reproduction and implementation of the research paper *"Password Guessing Using Large Language Models"* (USENIX Security 2025). I am **not** the author of the original paper, nor was I involved in its research or publication. Full credit for the concept and methodology belongs to **Yunkai Zou, Maoxiang An, and Ding Wang** (Nankai University).
* **Educational Purpose Only:** This tool is intended **solely for educational purposes and security research**. It is designed to help security professionals, companies, institutions, and casual users understand the risks of LLM-based password attacks and improve defense mechanisms.
* **No Liability:** The author of this repository is not responsible for any misuse of this software. You may not use this tool to attack targets without explicit, authorized consent. **Any illegal use of this software is strictly prohibited.**
