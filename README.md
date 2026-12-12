<div align="center">

# Diffusion Models

### Hands-on notebooks: pretrained, from scratch and fine-tuned

**Hemant Thapa** · ID 4084551 · [u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)
University of East London · CN7041 The Fundamentals of Artificial Intelligence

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
| 1 | [Segmind Tiny-SD](#chapter-1--segmind-tiny-sd) | Generate images with a pretrained Stable Diffusion pipeline | [`ch01_tiny_sd.ipynb`](#) | Done |
| 2 | [From Scratch and Fine-Tuned](#chapter-2--from-scratch-and-fine-tuned) | Train a small U-Net, then adapt tiny-sd with LoRA | [`ch02_scratch_and_lora.ipynb`](#) | Done |

Each chapter below follows the same layout: **Goal, What it does, Results, Outputs, Limitations**.

---

## Setup (shared by all chapters)

```bash
# Python 3.10+ recommended
pip install -U torch diffusers transformers accelerate peft pillow pandas matplotlib huggingface_hub
```

**Tested on:** Apple Silicon (`mps`) with a CPU fallback. Seeds are fixed with `set_seed(42)`.

**Folder layout**

```text
.
├── README.md
├── notebooks/                 # one notebook per chapter
├── model_diffusion/
│   └── tiny-sd/               # segmind/tiny-sd, downloaded in Chapter 1
├── data_diffusion/            # generated images + meta.json (Chapter 2)
└── runs_diffusion/            # checkpoints (Chapter 2)
```

---

## Chapter 1 · Segmind Tiny-SD

> Use a small pretrained Stable Diffusion model to turn text prompts into images.

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Diffusers-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Diffusers">
  <img src="https://img.shields.io/badge/segmind%2Ftiny--sd-0F9D58?style=flat-square" alt="tiny-sd">
  <img src="https://img.shields.io/badge/MPS%20%2F%20CPU-000000?style=flat-square&logo=apple&logoColor=white" alt="MPS / CPU">
</p>

### Goal

Understand how a diffusion model creates an image by gradually removing noise, and control the process with a text prompt and a few settings.

### What it does

| Step | What happens |
|------|--------------|
| **1. Imports** | PyTorch, Diffusers, Matplotlib, Hugging Face Hub, `Path`. |
| **2. Inspect** | List the files and sizes of `segmind/tiny-sd` through the Hugging Face API, without downloading weights. |
| **3. Load locally** | `StableDiffusionPipeline` with `local_files_only=True` (text encoder, U-Net and VAE). |
| **4. Device** | Use Apple MPS if available, otherwise CPU, and enable attention slicing to save memory. |
| **5. Prompt** | Describe the image, for example `"a red ball on green grass"`. |
| **6. Settings** | Random seed, inference steps, guidance scale, height and width. |
| **7. Generate** | Start from random latent noise; the U-Net predicts and removes noise step by step, guided by the prompt. |
| **8. Decode** | The VAE decoder turns the final latent into a pixel image. |
| **9. Save** | Show with Matplotlib and save as PNG. |
| **10. Reusable function** | `generate_image(prompt, filename, steps, guidance, size, seed)`. |

#### The maths behind it

A diffusion model has two sides: a fixed **forward** process that adds noise, and a learned **reverse** process that removes it.

**1. Forward process: add noise**

One small step at a time:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t \mathbf{I}\right)$$

Or jump straight to any step `t`:

$$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

$$\alpha_t = 1-\beta_t, \qquad \bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$$

**2. Reverse process: remove noise**

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\left(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\right)$$

**3. Training objective: predict the noise**

$$L_{\text{simple}} = \mathbb{E}_{x_0,\,\epsilon,\,t}\left[\,\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2\,\right]$$

**4. Text conditioning**

$$\epsilon_\theta(x_t, t, c)$$

**Symbols**

| Symbol | Meaning |
|:------:|---------|
| $x_0$ | Original (clean) image |
| $x_t$ | Noisy image at timestep $t$ |
| $\beta_t$ | Noise schedule (how much noise is added at step $t$) |
| $\alpha_t,\ \bar{\alpha}_t$ | Signal kept at step $t$, and its running product |
| $\epsilon$ | Random Gaussian noise that was added |
| $\epsilon_\theta$ | Noise predicted by the neural network (U-Net) |
| $\mu_\theta,\ \Sigma_\theta$ | Predicted mean and variance of the reverse step |
| $c$ | Encoded text prompt |
| $\mathcal{N}$, $\mathbf{I}$ | Gaussian distribution, identity matrix |

### Results

**Model files** (download size 1.06 GB)

| Component | Size |
|-----------|-----:|
| U-Net | 646.9 MB |
| Text encoder | 246.2 MB |
| VAE | 167.4 MB |

**Default generation settings:** 25 steps, guidance 7.5, 384 x 384, seed 42.

Prompts tried: a red ball in a park, a cat on a chair, a house on a hill, a cosy bookshop at night, Van Gogh's *The Starry Night*, and a meditating Buddha inside an ancient tree.

### Outputs

<details>
<summary>Files this chapter produces</summary>

| File | Description |
|------|-------------|
| `ch6_diffusion_samples.png` | Two images from one prompt |
| `ch6_basic_prompts.png` | Three simple prompts side by side |
| `ch6_bookshop.png` | Bookshop at night |
| `starry_night.png` | Van Gogh style painting |
| `buddha_painting.png` | Meditating Buddha under a Bodhi tree |
| `buddha_inside_ancient_tree.png` | Buddha inside a hollow tree |

</details>

### Limitations

- Tiny-SD is a small distilled model, so fine detail, faces and text are weak.
- Results change with the seed, steps and guidance scale, and each setting was tried only a few times.
- Quality was judged by eye, with no numeric score.

---

## Chapter 2 · From Scratch and Fine-Tuned

> Train a small diffusion model from random weights, then adapt a pretrained one with LoRA.

<p>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Diffusers-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Diffusers">
  <img src="https://img.shields.io/badge/PEFT%20%2F%20LoRA-8A2BE2?style=flat-square&logo=huggingface&logoColor=white" alt="PEFT LoRA">
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
</p>

### Goal

Learn how a diffusion model is trained by building one, then see how LoRA adapts a large pretrained model cheaply.

### What it does

| Part | What happens |
|------|--------------|
| **1. Data** | `tiny-sd` writes a labelled set: **4 colours x 6 objects x 20 = 480 images** (432 train / 24 val / 24 test, resized to 64x64). |
| **2. Model** | Conditional **U-Net** (3.30 M parameters) with timestep embedding, colour and object labels, and self-attention without a causal mask (every pixel looks at every pixel). |
| **3. Training** | DDPM objective, cosine schedule, min-SNR loss weighting, EMA, classifier-free guidance (10% label dropout), AdamW with warm-up and cosine decay. |
| **4. Sampling** | DDIM (eta = 0) and DDPM-like (eta = 1) samplers, adjustable steps and guidance scale. |
| **5. Conditioning check** | Mean colour of generated images compared with the real class colour. |
| **6. LoRA** | Fine-tune the pretrained `tiny-sd` U-Net (rank 8, on `to_q`, `to_k`, `to_v`, `to_out.0`) with the trigger word `mystyle`. |
| **7. Style tests** | Try the LoRA model on scenery, design, famous painting styles and portraits. |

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

### Outputs

<details>
<summary>Files this chapter produces</summary>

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
| `lake_boat.png`, `scenery_1-5.png` | LoRA scenery tests |
| `design_1-5.png` | LoRA design tests |
| `famous_painting_1-5.png` | LoRA famous-painting-style tests |
| `portrait_1-5.png` | LoRA portrait tests |
| `runs_diffusion/ch6_unet_best.pt` | Best EMA U-Net weights |
| `runs_diffusion/ch6_lora_best.pt` | Best LoRA adapter weights |

</details>

### Run it

1. Finish Chapter 1 first, so `model_diffusion/tiny-sd` exists (about 1.06 GB; keep roughly 2.5x free disk space).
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
     1. Add a row to the "Chapters" table at the top.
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

### Outputs
<details>
<summary>Files this chapter produces</summary>

| File | Description |
|------|-------------|
| `chN_...` | ... |

</details>

### Limitations
- ...

---

END
-->

<div align="center">

&copy; Hemant Thapa 2026

</div>
