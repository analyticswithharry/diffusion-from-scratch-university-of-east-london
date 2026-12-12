<div align="center">

# The Fundamentals of Artificial Intelligence

### Hands-on notebooks: from attention to diffusion

**Hemant Thapa** · ID 4084551 · [u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)
University of East London · CN7041

<!-- Tech stack icons: add or remove a badge when a new chapter uses a new tool.
     Icon names come from https://simpleicons.org -->
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Apple%20Silicon-000000?style=for-the-badge&logo=apple&logoColor=white" alt="Apple Silicon">
</p>

</div>

---

## Chapters

| # | Chapter | Topic | Notebook | Status |
|:-:|---------|-------|----------|:------:|
| 1 | Chapter 1 | *(add title)* | [`ch01.ipynb`](#) | To add |
| 2 | Chapter 2 | *(add title)* | [`ch02.ipynb`](#) | To add |
| 3 | Chapter 3 | *(add title)* | [`ch03.ipynb`](#) | To add |
| 4 | Chapter 4 | *(add title)* | [`ch04.ipynb`](#) | To add |
| 5 | Chapter 5 | *(add title)* | [`ch05.ipynb`](#) | To add |
| 6 | [Chapter 6](#chapter-6--diffusion-models) | Diffusion models: from scratch and fine-tuned | [`ch06_diffusion.ipynb`](#) | Done |

Each chapter below follows the same layout: **Goal, What it does, Results, Figures, Outputs, Limitations**.

---

## Setup (shared by all chapters)

```bash
# Python 3.10+ recommended
pip install -U torch diffusers transformers accelerate peft pillow pandas matplotlib huggingface_hub
```

**Tested on:** Apple Silicon (`mps`) with a CPU fallback. Seeds are fixed with `set_seed(42)`.

**Suggested folder layout**

```text
.
├── README.md
├── notebooks/                 # one notebook per chapter
├── model_diffusion/
│   └── tiny-sd/               # downloaded segmind/tiny-sd (Chapter 6)
├── data_diffusion/            # generated images + meta.json (Chapter 6)
└── runs_diffusion/            # checkpoints (Chapter 6)
```

---

## Chapter 6 · Diffusion Models

> Train a small diffusion model from random weights, then adapt a pretrained one with LoRA.

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Diffusers-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Diffusers">
  <img src="https://img.shields.io/badge/PEFT%20%2F%20LoRA-8A2BE2?style=flat-square&logo=huggingface&logoColor=white" alt="PEFT LoRA">
  <img src="https://img.shields.io/badge/Stable%20Diffusion-tiny--sd-0F9D58?style=flat-square" alt="tiny-sd">
</p>

### Goal

Understand how a diffusion model turns noise into an image, by building one, using one, and fine-tuning one.

### What it does

| Part | What happens |
|------|--------------|
| **0. Pretrained pipeline** | Load `segmind/tiny-sd` locally and generate images from text (steps, guidance, size, seed). |
| **1. Data** | `tiny-sd` writes a labelled set: **4 colours x 6 objects x 20 = 480 images** (432 train / 24 val / 24 test, resized to 64x64). |
| **2. Model** | Conditional **U-Net** (3.30 M parameters) with timestep embedding, colour and object labels, and self-attention (the Chapter 1 attention without the causal mask). |
| **3. Training** | DDPM objective, cosine schedule, min-SNR loss weighting, EMA, classifier-free guidance (10% label dropout), AdamW with warm-up and cosine decay. |
| **4. Sampling** | DDIM (eta = 0) and DDPM-like (eta = 1) samplers, adjustable steps and guidance scale. |
| **5. Conditioning check** | Mean colour of generated images compared with the real class colour. |
| **6. LoRA** | Fine-tune the pretrained `tiny-sd` U-Net (rank 8, on `to_q`, `to_k`, `to_v`, `to_out.0`) with the trigger word `mystyle`. |

### Results

**From scratch** (noise-prediction MSE, EMA weights, lower is better; 1.0 = predicting zero noise)

| Split | Noise MSE |
|-------|:---------:|
| Train | 0.1022 |
| Val | 0.1064 |
| Test | 0.0959 |

Training took about 13.6 min for 100 epochs, and the best epoch was 100.

**LoRA fine-tuning** (5 epochs; 863,232 trainable of 324,248,196 parameters)

| Model | Val loss | Test loss |
|-------|:--------:|:---------:|
| tiny-sd (base) | 0.0903 | 0.1122 |
| tiny-sd + LoRA | **0.0815** | **0.0968** |

**Colour conditioning** (distance to class mean colour, lower is closer)

| Source | Distance |
|--------|:--------:|
| Real test images | 0.3909 |
| Generated, w = 1.0 | 0.3676 |
| Generated, w = 3.0 | 0.3484 |
| Generated, w = 5.0 | 0.3586 |

**Sampler speed** (seconds per image at 10 / 25 / 50 / 100 steps)

| Sampler | 10 | 25 | 50 | 100 |
|---------|:--:|:--:|:--:|:---:|
| DDIM | 0.094 | 0.234 | 0.428 | 0.832 |
| DDPM-like | 0.084 | 0.204 | 0.421 | 0.884 |

### Figures

| Figure | What it shows |
|--------|---------------|
| [`ch6_dataset_samples.png`](ch6_dataset_samples.png) | Random images from the training data |
| [`ch6_scratch_samples.png`](ch6_scratch_samples.png) | From-scratch samples, every colour and object |
| [`ch6_cfg_scale.png`](ch6_cfg_scale.png) | Effect of the guidance scale |
| [`ch6_denoising_steps.png`](ch6_denoising_steps.png) | Noise turning into an image |
| [`ch6_lora_before_after.png`](ch6_lora_before_after.png) | Base model vs LoRA, same prompts and seeds |
| [`ch6_lora_results.png`](ch6_lora_results.png) | LoRA loss curves and test loss |

### Outputs

<details>
<summary>Every file this chapter produces</summary>

| File | Description |
|------|-------------|
| `ch6_dataset_samples.png` | Random images from the dataset |
| `ch6_training_curves.png` | Train and validation loss curves |
| `ch6_scores.csv` | Train / val / test noise MSE |
| `ch6_scratch_samples.png` | All 24 colour x object samples |
| `ch6_cfg_scale.png` | Effect of guidance scale w |
| `ch6_sampler_comparison.csv` | DDIM vs DDPM-like timing |
| `ch6_denoising_steps.png` | Denoising trajectory |
| `ch6_conditioning.csv` | Colour-distance check |
| `ch6_lora_scores.csv` | Base vs LoRA loss |
| `ch6_lora_results.png` | LoRA curves and test loss |
| `ch6_lora_before_after.png` | Same prompts and seeds, adapter off vs on |
| `ch6_diffusion_samples.png`, `ch6_basic_prompts.png`, `ch6_bookshop.png` | Pretrained pipeline demos |
| `runs_diffusion/ch6_unet_best.pt` | Best EMA U-Net weights |
| `runs_diffusion/ch6_lora_best.pt` | Best LoRA adapter weights |

</details>

### Run it

1. Download `segmind/tiny-sd` into `model_diffusion/tiny-sd` (about 1.06 GB; keep roughly 2.5x free disk space).
2. Run the notebook top to bottom. Image generation is resumable through `meta.json`.
3. Tip: set `epochs=5` first to check the speed, then run the full 100.

### Limitations

- The images come from `tiny-sd` itself, so the from-scratch model learns a pretrained model's style.
- The LoRA gain shows adaptation to that style, not new knowledge.
- About 480 images from one generator, with one seed per experiment.
- Scores are noise-prediction losses on a small held-out set (24 images), not a benchmark such as FID.
- The colour-distance check is only a coarse proxy.

---

<!-- ============================================================
     NEW CHAPTER TEMPLATE
     1. Update the row in the "Chapters" table at the top.
     2. Copy everything between START and END below the last chapter.
     3. Replace N, the title and the content. Delete any block you don't need.
     4. Stack icons: copy a badge line from the top of this file and change the name, hex colour and logo.
     ============================================================

START

## Chapter N · Title

> One-sentence summary.

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

### Goal
...

### What it does
| Part | What happens |
|------|--------------|
| ... | ... |

### Results
| Model | Metric |
|-------|:------:|
| ... | ... |

### Figures
| Figure | What it shows |
|--------|---------------|
| [`chN_figure.png`](chN_figure.png) | ... |

### Outputs
<details>
<summary>Files produced</summary>

| File | Description |
|------|-------------|
| `chN_...` | ... |

</details>

### Limitations
- ...

---

END
-->

## Notes

- Chapters build on each other: later chapters reuse ideas from earlier ones (for example attention, train/validation/test splits, best-checkpoint saving, LoRA).
- All work is for learning, so results are small-scale and not state of the art.

<div align="center">

&copy; Hemant Thapa 2026

</div>
