## Diffusion model - Segmind Tiny-SD

#### University of East London

Hemant Thapa

ID : 4084551

Email : u4084551@uel.ac.uk

## What is a Diffusion Model?

A **Diffusion Model** is a type of generative artificial intelligence (Generative AI) designed to create new data, particularly realistic images, by learning how to gradually remove noise. It works through two main processes: the forward process and the reverse process. During the forward process, an existing image is progressively corrupted by adding small amounts of random Gaussian noise until its original structure becomes almost impossible to recognise. During training, the model learns the patterns involved in this noise-adding process and, more importantly, how to predict the noise introduced at each step. In the reverse process, the trained model starts with random noise and gradually removes it through multiple denoising steps, eventually producing a meaningful image.

In text-to-image generation, diffusion models combine this denoising process with a text encoder that interprets the user's natural-language prompt. The text description guides the model towards generating an image that reflects the requested objects, environment, colours and visual characteristics. For example, providing a prompt such as *"a cozy independent bookshop at night, warm amber lamps, floor-to-ceiling wooden shelves and rain streaking the window"* allows the model to generate an image based on the described scene. Each denoising step progressively refines the visual representation until the final image is produced.

In this practical implementation, we use a pretrained **Stable Diffusion pipeline** to generate images from text prompts. Rather than training the model from scratch, we use its previously learned parameters and control the generation process through settings such as the number of inference steps, guidance scale, image dimensions and random seed. The number of inference steps determines how many denoising iterations are performed, while the guidance scale controls how strongly the generated image follows the text prompt. Overall, diffusion models demonstrate how generative AI can transform random noise into meaningful visual content through learned patterns and iterative denoising.


### Mathematical Formulation of Diffusion Models

Diffusion models operate through two main mathematical processes: the forward diffusion process and the reverse denoising process.

#### 1. Forward Process (Adding Noise)

The forward process gradually adds Gaussian noise to an original image over multiple timesteps.

The mathematical formulation is:

$$
q(x_t \mid x_{t-1}) =
\mathcal{N}(x_t;
\sqrt{1-\beta_t}x_{t-1},
\beta_t I)
$$


- $x_0$ = Original image.
- $x_t$ = Noisy image at timestep $t$.
- $\beta_t$ = Noise variance schedule.
- $I$ = Identity matrix.
- $\mathcal{N}$ = Gaussian distribution.

#### 2. Direct Forward Sampling

The noisy image can be calculated directly from the original image without processing every intermediate timestep.

$$
x_t = \sqrt{\bar{\alpha}_t}x_0
+ \sqrt{1-\bar{\alpha}_t}\epsilon
$$


$$
\alpha_t = 1-\beta_t
$$

$$
\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s
$$

Here, $\epsilon \sim \mathcal{N}(0,I)$ represents randomly sampled Gaussian noise.

#### 3. Reverse Process (Removing Noise)

The reverse process gradually removes noise to generate a meaningful image.

$$
p_\theta(x_{t-1} \mid x_t) =
\mathcal{N}(x_{t-1};
\mu_\theta(x_t,t),
\Sigma_\theta(x_t,t))
$$


- $p_\theta$ = Learned reverse probability distribution.
- $\theta$ = Model parameters.
- $\mu_\theta$ = Predicted mean.
- $\Sigma_\theta$ = Predicted variance.
- $x_t$ = Current noisy image.
- $x_{t-1}$ = Image with reduced noise.

#### 4. Noise Prediction Objective

During training, the neural network learns to predict the noise added to the original image. The objective is to minimise the mean squared error between actual and predicted noise.

$$
\mathcal{L}_{simple} =
\mathbb{E}_{x_0,\epsilon,t}
\left[
\left\|
\epsilon -
\epsilon_\theta(x_t,t)
\right\|^2
\right]
$$


- $\epsilon$ = Actual Gaussian noise.
- $\epsilon_\theta$ = Noise predicted by the neural network.
- $x_t$ = Noisy image at timestep $t$.
- $t$ = Randomly selected diffusion timestep.

#### 5. Text-Conditioned Noise Prediction

In text-to-image diffusion models, the noise prediction is conditioned on an encoded text prompt.

$$
\epsilon_\theta(x_t,t,c)
$$

$c$ represents the encoded text prompt.

This conditioning allows the model to generate images that correspond to the user's natural-language description.



## Diffusion Model Architecture

```mermaid
flowchart TD
    A["Original Training Image (x₀)"] --> B["Forward Diffusion Process"]
    B --> C["Add Gaussian Noise (ε)"]
    C --> D["Noisy Image (xₜ)"]
    D --> E["Noise Prediction Network (U-Net)"]
    E --> F["Predicted Noise (εθ)"]
    F --> G["Calculate MSE Loss"]
    G --> H["Update Model Parameters"]

    I["Text Prompt"] --> J["Text Encoder"]
    J --> K["Text Embeddings (c)"]

    L["Random Gaussian Noise"] --> M["Reverse Denoising Process"]
    K --> N["Text-Conditioned U-Net"]
    M --> N
    N --> O["Predict and Remove Noise"]
    O --> P{"More Denoising Steps?"}
    P -->|Yes| N
    P -->|No| Q["Final Latent Representation"]
    Q --> R["VAE Decoder"]
    R --> S["Generated Image"]
```



| # | Model Name | Hugging Face Repo ID | Approx. Size | Format / Precision | Best For |
|---|---|---|---|---|---|
| 1 | DDPM Cat (Tiny Toy) | `google/ddpm-cat-256` | ~0.45 GB | FP32 / FP16 | Learning basic denoising math in seconds |
| 2 | Segmind Tiny-SD | `segmind/tiny-sd` | ~1.06 GB | FP16 (Diffusers) | Ultra-light Python pipeline practice |
| 3 | Core ML SD 2.1-base (6-bit) | `apple/coreml-stable-diffusion-2-1-base-palettized` | ~1.14 GB | Core ML (6-bit) | Native M3 Neural Engine speed |
| 4 | SDXS-512-0.9 (1-Step) | `IDKiro/sdxs-512-0.9` | ~1.30 GB | FP16 (Diffusers) | Instant 1-step generation on low RAM |
| 5 | Core ML SD 1.5 (6-bit) | `apple/coreml-stable-diffusion-v1-5-palettized` | ~1.56 GB | Core ML (6-bit) | Best quality under 2 GB on M3 |
| 6 | Segmind Small-SD | `segmind/small-sd` | ~1.65 GB | FP16 (Diffusers) | Faster SD 1.5 alternative in Python |
| 7 | aMUSEd-512 | `amused/amused-512` | ~1.70 GB | FP16 (Masked) | Fast masked image generation & inpainting |
| 8 | Stable Diffusion 3.5 Medium (Q4) | `city96/stable-diffusion-3.5-medium-gguf` | ~1.80 GB | GGUF (Q4_K_M) | Modern DiT architecture on tight storage |
| 9 | Stable Diffusion 1.5 (FP16) | `stable-diffusion-v1-5/stable-diffusion-v1-5` | ~2.13 GB | FP16 (Diffusers) | Standard Python tutorials, LoRAs & ControlNet |
| 10 | Stable Diffusion 2.1-base (FP16) | `sd2-community/stable-diffusion-2-1-base` | ~2.20 GB | FP16 (Diffusers) | 512x512 baseline experiments |
| 11 | DreamShaper 8 (FP16) | `Lykon/dreamshaper-8` | ~2.13 GB | FP16 (Safetensors) | Artistic & stylized SD 1.5 fine-tune |
| 12 | Realistic Vision V6.0 B1 (FP16) | `SG161222/Realistic_Vision_V6.0_B1_noVAE` | ~2.13 GB | FP16 (Safetensors) | Photorealistic portraits & scenes |
| 13 | Anything V4.0 (FP16) | `xyn-ai/anything-v4.0` | ~2.13 GB | FP16 (Diffusers) | Anime & illustration style practice |
| 14 | epiCRealism (FP16) | `emilianJR/epiCRealism` | ~2.13 GB | FP16 (Safetensors) | High-detail photography prompts |
| 15 | OpenJourney v4 (FP16) | `prompthero/openjourney-v4` | ~2.13 GB | FP16 (Diffusers) | Midjourney-style artistic prompts |
| 16 | SD-Turbo (FP16) | `stabilityai/sd-turbo` | ~2.50 GB | FP16 (Diffusers) | Real-time 1–4 step generation in Python |
| 17 | SDXL-Turbo (Q4 GGUF) | `FraserB-dev/sdxl-turbo-gguf` | ~2.70 GB | GGUF (Q4) | Best speed-to-sharpness ratio under 3 GB |
| 18 | Segmind Vega (FP16) | `segmind/Segmind-Vega` | ~2.80 GB | FP16 (Diffusers) | Distilled SDXL (70% smaller than full SDXL) |
| 19 | SSD-1B (Segmind SDXL) | `segmind/SSD-1B` | ~3.90 GB | FP16 (Diffusers) | High-res 1024x1024 SDXL quality under 4 GB |
| 20 | Stable Diffusion 1.5 (Full/Pruned) | `stable-diffusion-v1-5/stable-diffusion-v1-5` | ~4.27 GB | FP32 / Pruned CKPT | Full-precision weights for fine-tuning/training |



```python
import shutil
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
```


## Tiny Stable Diffusion – Implementation Architecture

```mermaid
flowchart TD
    A["Start"] --> B["Import Python Libraries"]
    B --> C["Hugging Face Hub"]
    C --> D["Inspect Tiny-SD Model Files"]
    D --> E["Load Pretrained Model Locally"]
    E --> F["StableDiffusionPipeline"]

    F --> G["Configure Device"]
    G --> H["MPS / CPU"]
    H --> I["Enable Attention Slicing"]
    I --> J["Model Ready"]

    J --> K["Define Text Prompt"]
    K --> L["Set Random Seed"]
    L --> M["Configure Inference Parameters"]

    M --> N["Generate Image"]
    N --> O["Initial Random Latent Noise"]
    O --> P["Iterative Denoising"]
    P --> Q["VAE Decoder"]
    Q --> R["Final Generated Image"]

    R --> S["Display Using Matplotlib"]
    S --> T["Save Image as PNG"]

    J --> U["Create generate_image() Function"]
    U --> V["Custom Prompt and Parameters"]
    V --> N

    style A fill:#263238,color:#fff
    style J fill:#1565C0,color:#fff
    style R fill:#2E7D32,color:#fff
    style U fill:#6A1B9A,color:#fff
    style T fill:#2E7D32,color:#fff
```

### Workflow 

The implementation begins by inspecting and loading the pretrained Tiny-SD model from the local directory. We configure the computing device, enable attention slicing and initialise the Stable Diffusion pipeline. Next, we provide text prompts and generation parameters to produce images through iterative latent denoising. The VAE decoder converts the final latent representation into an image, which is displayed and saved using Matplotlib. Finally, we implement a reusable `generate_image()` function to simplify individual image generation with custom prompts and parameters.


#### 1. Import Python Libraries

We begin by importing the libraries required for the implementation.

- **PyTorch:** Handles tensor operations and model computation.
- **Diffusers:** Provides the Stable Diffusion pipeline.
- **Matplotlib:** Displays and visualises generated images.
- **Hugging Face Hub:** Provides access to model information and pretrained model files.
- **Path:** Helps manage local directories and file paths.

#### 2. Inspect the Pretrained Model

We use the Hugging Face API to retrieve information about the Tiny-SD model, including its available files and their sizes.

This allows us to understand the model structure before loading it. Inspecting model information does not download the model weights.

#### 3. Load the Model Locally

We load the pretrained Tiny-SD model using `StableDiffusionPipeline`.

The pipeline combines the components required for image generation, including the text encoder, denoising network and Variational Autoencoder (VAE).

We use `local_files_only=True` to ensure that the model is loaded from the local directory rather than downloaded again.

#### 4. Configure the Computing Device

Next, we check whether Apple's Metal Performance Shaders (MPS) are available.

- **MPS:** Uses Apple GPU acceleration when supported.
- **CPU:** Provides an alternative when MPS is unavailable.

We also enable attention slicing to help reduce memory consumption during inference.

#### 5. Define the Text Prompt

Once the model is ready, we provide a text prompt describing the image we want to generate.

For example:

```python
prompt = "a red ball on green grass"
```

The text prompt provides the semantic information that guides the image-generation process.

#### 6. Configure Generation Parameters

We configure the parameters that influence the generated image.

- **Random seed:** Controls the initial random noise, helping make results reproducible.
- **Inference steps:** Determines how many denoising steps are performed.
- **Guidance scale:** Controls how strongly the generated image follows the text prompt.
- **Height and width:** Define the output image dimensions.

These parameters influence the generation process and the resulting image.

#### 7. Generate the Image Through Diffusion

This is the central stage of the workflow.

The model begins with random noise in latent space. Its denoising network, commonly called a U-Net, progressively predicts and removes noise over multiple inference steps.

The text prompt conditions this process, guiding the model towards an image that matches the requested description.

The process follows these steps:

1. Generate initial random latent noise.
2. Predict the noise present in the latent representation.
3. Remove the predicted noise.
4. Repeat the process over the configured inference steps.
5. Produce the final denoised latent representation.

#### 8. Decode the Latent Representation

After denoising, the VAE decoder converts the final latent representation into an image in pixel space.

This is important because Stable Diffusion performs denoising in a compressed latent space rather than directly manipulating every image pixel.

#### 9. Display and Save the Generated Image

Finally, we use Matplotlib to display the generated image and save it as a PNG file.

This allows us to inspect the output and retain the generated image for later use.

#### 10. Create a Reusable Generation Function

We define `generate_image()` to make the process reusable.

Instead of repeating the entire pipeline, we can call the function with different prompts, image sizes, inference steps, guidance scales and random seeds.

For example:

```python
image = generate_image(
    prompt="a cosy bookshop at night",
    filename="bookshop.png",
    steps=25,
    guidance=7.5,
    size=384,
    seed=42
)
```

This makes experimentation easier because we can generate different images while keeping the underlying model and workflow unchanged.


```python
info = HfApi().model_info("segmind/tiny-sd", files_metadata=True)
for f in sorted(info.siblings, key=lambda x: -(x.size or 0)):
    print(f"{(f.size or 0)/1e6:9.1f} MB  {f.rfilename}")
```

        646.9 MB  unet/diffusion_pytorch_model.bin
        246.2 MB  text_encoder/pytorch_model.bin
        167.4 MB  vae/diffusion_pytorch_model.bin
          1.1 MB  tokenizer/vocab.json
          0.5 MB  grid_tiny.png
          0.5 MB  tokenizer/merges.txt
          0.4 MB  val_imgs_grid.png
          0.1 MB  comparision1.png
          0.0 MB  graph.png
          0.0 MB  .gitattributes
          0.0 MB  README.md
          0.0 MB  vae/config.json
          0.0 MB  unet/config.json
          0.0 MB  tokenizer/tokenizer_config.json
          0.0 MB  text_encoder/config.json
          0.0 MB  scheduler/scheduler_config.json
          0.0 MB  model_index.json
          0.0 MB  tokenizer/special_tokens_map.json



```python
# api_token = " "


# REPO = "segmind/tiny-sd"
# SD_DIR = Path.cwd() / "model_diffusion" / "tiny-sd"
# SD_DIR.mkdir(parents=True, exist_ok=True)
# PATTERNS = ["*.json", "*.txt", "*.bin"]

# # 1. How big is the download?
# from fnmatch import fnmatch
# files = HfApi().model_info(REPO, files_metadata=True).siblings
# need = sum((f.size or 0) for f in files if any(fnmatch(f.rfilename, p) for p in PATTERNS))

# def free_gb():
#     return shutil.disk_usage(SD_DIR).free / 1e9

# def clear_cache():
#     shutil.rmtree(Path.home() / ".cache/huggingface/xet", ignore_errors=True)
#     shutil.rmtree(SD_DIR / ".cache", ignore_errors=True)

# print(f"Download size: {need/1e9:.2f} GB | Free space: {free_gb():.1f} GB")

# # 2. Downloads need temporary space too, so ask for about 2.5x
# required = need * 2.5 / 1e9
# if free_gb() < required:
#     raise SystemExit(f"Not enough space. Free at least {required:.1f} GB, then run this cell again.")

# # 3. Download, with one retry after clearing the cache
# for attempt in (1, 2):
#     try:
#         snapshot_download(repo_id=REPO, local_dir=SD_DIR, token=False, allow_patterns=PATTERNS)
#         break
#     except (RuntimeError, OSError) as e:
#         print(f"Attempt {attempt} failed: {e}")
#         if attempt == 2 or "No space" not in str(e):
#             raise
#         clear_cache()
#         print(f"Cleared cache. Free space now: {free_gb():.1f} GB. Retrying...")

# # 4. Check the result
# size = sum(f.stat().st_size for f in SD_DIR.rglob("*") if f.is_file())
# print("Saved to:", SD_DIR)
# print("Size:", round(size / 1e9, 2), "GB")
# for p in ["unet", "text_encoder", "vae"]:
#     print(p, "->", [f.name for f in (SD_DIR / p).iterdir()])
```

    Download size: 1.06 GB | Free space: 6.3 GB



    Downloading bytes:           |  0.00B            



    Reconstructing (incomplete total...): |          |  0.00B /  0.00B            



    Fetching 12 files:   0%|          | 0/12 [00:00<?, ?it/s]


    Saved to: /Users/hemantkumarthapa/Desktop/CN7041 2627 (T1) The Fundamentals of Artificial Intelligence (OC)/Diffusion Model/model_diffusion/tiny-sd
    Size: 1.06 GB
    unet -> ['config.json', 'diffusion_pytorch_model.bin']
    text_encoder -> ['config.json', 'pytorch_model.bin']
    vae -> ['config.json', 'diffusion_pytorch_model.bin']



```python
import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt
import accelerate
print("accelerate", accelerate.__version__)
from diffusers import StableDiffusionPipeline
from diffusers.utils import logging as dlog
```

    accelerate 1.16.0



```python
dlog.set_verbosity_error()   # hides warnings, still shows real errors

device = "mps" if torch.backends.mps.is_available() else "cpu"
SD_DIR = Path.cwd() / "model_diffusion" / "tiny-sd"

pipe = StableDiffusionPipeline.from_pretrained(
    SD_DIR, dtype=torch.float16, local_files_only=True,
    use_safetensors=False,
    low_cpu_mem_usage=False,
    safety_checker=None, requires_safety_checker=False,
).to(device)
pipe.enable_attention_slicing()
print("Loaded on", device)
```


    Loading pipeline components...:   0%|          | 0/5 [00:00<?, ?it/s]



    Loading weights:   0%|          | 0/196 [00:00<?, ?it/s]


    Loaded on mps



```python
prompt = "a small red ball in a green park, children's book illustration"
generator = torch.Generator("cpu").manual_seed(42)

images = pipe(prompt, num_inference_steps=25, guidance_scale=7.5,
              height=384, width=384, num_images_per_prompt=2,
              generator=generator).images

fig, ax = plt.subplots(1, len(images), figsize=(10, 5))
for a, im in zip(ax, images):
    a.imshow(im); a.axis("off")
plt.tight_layout()
plt.savefig("ch6_diffusion_samples.png", dpi=200)
plt.show()
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_13_1.png)
    



```python
prompts = [
    "a red ball on green grass",
    "a cat sitting on a chair",
    "a house on a hill, sunny day",
]

images = []
for i, p in enumerate(prompts):
    g = torch.Generator("cpu").manual_seed(42 + i)
    img = pipe(p, num_inference_steps=25, guidance_scale=7.5,
               height=384, width=384, generator=g).images[0]
    images.append(img)

fig, ax = plt.subplots(1, len(images), figsize=(14, 5))
for a, im, p in zip(ax, images, prompts):
    a.imshow(im); a.set_title(p, fontsize=10); a.axis("off")
plt.tight_layout()
plt.savefig("ch6_basic_prompts.png", dpi=200)
plt.show()
```


      0%|          | 0/25 [00:00<?, ?it/s]



      0%|          | 0/25 [00:00<?, ?it/s]



      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_14_3.png)
    



```python
def generate_image(prompt, filename="generated_image.png",
                   steps=25, guidance=7.5, size=384, seed=42):

    g = torch.Generator("cpu").manual_seed(seed)

    img = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=size,
        width=size,
        generator=g
    ).images[0]

    plt.figure(figsize=(7, 7))
    plt.imshow(img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.show()

    return img

```


```python
prompt = (
    "cozy independent bookshop at night, warm amber lamps, "
    "floor-to-ceiling wooden shelves, rain streaking the window, "
    "soft bokeh street lights, medium format film look, natural grain"
)

image = generate_image(prompt, filename="ch6_bookshop.png")
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_16_1.png)
    



```python
prompt = (
    "a beautifully atmospheric independent bookshop on a rainy evening, "
    "warm golden light spilling from vintage brass pendant lamps, "
    "towering floor-to-ceiling dark walnut bookshelves filled with old books, "
    "a comfortable leather armchair beside a rain-covered window, "
    "a small wooden reading table with an open book and a steaming cup of coffee, "
    "soft reflections of glowing streetlights on wet cobblestone outside, "
    "rich amber and deep brown tones, intimate and peaceful atmosphere, "
    "cinematic composition, realistic textures, natural shadows, "
    "shallow depth of field, subtle 35mm film grain, "
    "professional architectural photography, ultra realistic, highly detailed"
)

image = generate_image(prompt, filename="ch6_bookshop.png")
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_17_1.png)
    



```python
prompt = (
    "oil painting of The Starry Night, Vincent van Gogh style, "
    "swirling deep blue night sky, glowing golden stars, "
    "bright crescent moon, dramatic flowing clouds, "
    "tall dark cypress tree in foreground, "
    "quiet village with glowing windows, distant mountains, "
    "thick expressive impasto brushstrokes, "
    "vibrant colours, post-impressionist masterpiece"
)

image = generate_image(prompt, filename="starry_night.png")
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_18_1.png)
    



```python
prompt = (
    "traditional Buddhist painting of Gautama Buddha meditating "
    "in a peaceful lotus position beneath a Bodhi tree, "
    "serene expression, closed eyes, golden halo, "
    "flowing saffron robes, delicate lotus flowers, "
    "soft golden sunlight, tranquil mountains, "
    "warm earthy colours, intricate details, "
    "traditional Asian painting, fine brushwork, "
    "spiritual atmosphere, masterpiece"
)

image = generate_image(prompt, filename="buddha_painting.png")
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_19_1.png)
    



```python
prompt = (
    "magnificent oil painting of Gautama Buddha meditating "
    "inside the enormous hollow trunk of an ancient sacred tree, "
    "sitting peacefully in lotus position, closed eyes, "
    "gentle expression, flowing golden saffron robes, "
    "massive twisted roots and branches surrounding him, "
    "soft golden sunlight streaming through the leaves, "
    "glowing fireflies, delicate lotus flowers, "
    "moss-covered roots, mystical forest atmosphere, "
    "warm emerald green and golden colours, "
    "dreamlike lighting, intricate brushwork, "
    "traditional Asian fine art, masterpiece"
)

image = generate_image(prompt, filename="buddha_inside_ancient_tree.png")
```


      0%|          | 0/25 [00:00<?, ?it/s]



    
![png](output_20_1.png)
    



```python
prompt = (
    "masterpiece oil painting of Buddha meditating inside "
    "the hollow trunk of a gigantic ancient tree, "
    "peaceful lotus pose, closed eyes, golden saffron robes, "
    "serene face, enormous twisted roots, glowing golden halo, "
    "sunlight filtering through dense emerald leaves, "
    "mystical forest, floating golden particles, "
    "soft mist, sacred atmosphere, rich green and gold tones, "
    "dreamlike lighting, expressive painterly brushstrokes, "
    "highly detailed traditional Asian art"
)

image = generate_image(
    prompt,
    filename="buddha_inside_ancient_tree.png",
    steps=30,
    guidance=7.5,
    size=384,
    seed=42
)
```


      0%|          | 0/30 [00:00<?, ?it/s]



    
![png](output_21_1.png)
    

