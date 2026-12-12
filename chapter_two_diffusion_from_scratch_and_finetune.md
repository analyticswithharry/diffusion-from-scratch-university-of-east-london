#  Diffusion Models, From Scratch and Fine-Tuned

#### University of East London

Hemant Thapa

ID : 4084551

Email : u4084551@uel.ac.uk

1. **Data.** The local `segmind/tiny-sd` model writes a small labelled image set (colour x object), in the same way Qwen wrote the stories in Chapter 4.
2. **From scratch.** A small conditional U-Net diffusion model (DDPM training, DDIM sampling, classifier-free guidance, EMA, cosine schedule, min-SNR loss weighting) is trained from random weights on that set. The attention layer is the Chapter 1 attention without the causal mask, because every pixel may look at every other pixel.
3. **Fine-tuning.** The pretrained tiny-sd U-Net is adapted with LoRA, and its held-out loss is compared before and after.

**Limitations:** the images come from tiny-sd itself, so the from-scratch model learns a pretrained model's style, and the LoRA gain shows adaptation to that style, not new knowledge. Scores are noise-prediction losses on a small held-out set, not a standard benchmark such as FID.


```python
# !pip install -U diffusers transformers accelerate peft pillow pandas matplotlib
```


```python
import math, copy, random, json, time, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import 
from diffusers import StableDiffusionPipeline
from diffusers.utils import logging as dlog
```


```python
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

set_seed()
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ROOT = Path.cwd()
# downloaded earlier
SD_DIR   = ROOT / "model_diffusion" / "tiny-sd"     
# generated images
DATA_DIR = ROOT / "data_diffusion"  
# checkpoints and figures
RUN_DIR  = ROOT / "runs_diffusion"                  
for d in (DATA_DIR, RUN_DIR): d.mkdir(exist_ok=True)

free = shutil.disk_usage(ROOT).free / 1e9
print(f"Device: {device} | Free disk: {free:.1f} GB | tiny-sd found: {SD_DIR.exists()}")
```

    Device: mps | Free disk: 1.1 GB | tiny-sd found: True


## 1. Data labelled image set written by tiny-sd


```python
s
COLORS  = ["red", "blue", "green", "yellow"]
OBJECTS = ["ball", "kite", "boat", "house", "tree", "cat"]
 # 4 x 6 x 20 = 480 images (raise for better results)
PER_COMBO = 20                       
META = DATA_DIR / "meta.json"

def load_sd(dtype=torch.float16):
    pipe = StableDiffusionPipeline.from_pretrained(
        SD_DIR, dtype=dtype, local_files_only=True, use_safetensors=False,
        low_cpu_mem_usage=False, safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe

def make_prompt(c, o):
    return f"a {c} {o}, simple flat illustration, plain white background"

def generate_dataset(per_combo=PER_COMBO, batch=4, size=256, steps=20):
    meta = json.loads(META.read_text()) if META.exists() else []
    have = {}
    for m in meta: have[(m["color"], m["object"])] = have.get((m["color"], m["object"]), 0) + 1
    pipe = load_sd()
    for ci, c in enumerate(COLORS):
        for oi, o in enumerate(OBJECTS):
            while have.get((ci, oi), 0) < per_combo:
                n = min(batch, per_combo - have.get((ci, oi), 0))
                g = torch.Generator("cpu").manual_seed(1000 + len(meta))
                imgs = pipe(make_prompt(c, o), num_inference_steps=steps, guidance_scale=7.5,
                            height=size, width=size, num_images_per_prompt=n, generator=g).images
                for im in imgs:
                    name = f"img_{len(meta):05d}.png"
                    im.save(DATA_DIR / name)
                    meta.append({"file": name, "color": ci, "object": oi, "prompt": make_prompt(c, o)})
                have[(ci, oi)] = have.get((ci, oi), 0) + n
                META.write_text(json.dumps(meta))          # resumable
                print(f"{len(meta)} images", end="\r")
    del pipe
    if device.type == "mps": torch.mps.empty_cache()
    return meta

meta = generate_dataset()
print("\nTotal images:", len(meta))
```


    Loading pipeline components...:   0%|          | 0/5 [00:00<?, ?it/s]



    Loading weights:   0%|          | 0/196 [00:00<?, ?it/s]


    
    Total images: 480



```python
# look at the data
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for a, m in zip(ax.ravel(), random.sample(meta, 12)):
    a.imshow(Image.open(DATA_DIR / m["file"])); a.axis("off")
    a.set_title(f"{COLORS[m['color']]} {OBJECTS[m['object']]}", fontsize=9)
plt.tight_layout(); plt.savefig("ch6_dataset_samples.png", dpi=200); plt.show()
```


    
![png](output_6_0.png)
    



```python
RES = 64

def to_tensor(path):
    im = Image.open(path).convert("RGB").resize((RES, RES), Image.LANCZOS)
    return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1

X = torch.stack([to_tensor(DATA_DIR / m["file"]) for m in meta])
C = torch.tensor([m["color"] for m in meta])
O = torch.tensor([m["object"] for m in meta])

set_seed()
perm = torch.randperm(len(X))
a, b = int(0.90 * len(X)), int(0.95 * len(X))
tr_idx, va_idx, te_idx = perm[:a], perm[a:b], perm[b:]

split = {k: (X[i], C[i], O[i]) for k, i in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]}

print({k: len(v[0]) for k, v in split.items()}, "| image tensor:", tuple(X.shape[1:]))
```

    {'train': 432, 'val': 24, 'test': 24} | image tensor: (3, 64, 64)


## 2. Model conditional U-Net 

The network predicts the noise that was added to an image. It receives the timestep (sinusoidal embedding, as in the Chapter 1 positions) and two class labels (colour and object). An extra "no label" index per label enables classifier-free guidance.


```python
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    ang = t[:, None].float() * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, dropout=0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin);  self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.e  = nn.Linear(emb, cout)
        self.n2 = nn.GroupNorm(8, cout); self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(F.silu(e))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)

class SelfAttn(nn.Module):
    #  Attention without the causal mask: every pixel attends to every pixel
    def __init__(self, c, heads=4):
        super().__init__()
        self.h = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
    def forward(self, x):
        B, C, H, W = x.shape
        z = self.norm(x).flatten(2).transpose(1, 2)               # B, HW, C
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        q, k, v = [t.view(B, H * W, self.h, C // self.h).transpose(1, 2) for t in (q, k, v)]
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(1, 2).reshape(B, H * W, C)
        return x + self.proj(o).transpose(1, 2).reshape(B, C, H, W)

class UNet(nn.Module):
    def __init__(self, base=64, mults=(1, 2, 2), n_colors=4, n_objs=6, emb=256):
        super().__init__()
        self.base, self.n_colors, self.n_objs = base, n_colors, n_objs
        self.t_mlp = nn.Sequential(nn.Linear(base, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.color_emb = nn.Embedding(n_colors + 1, emb)          # last index = no label
        self.obj_emb = nn.Embedding(n_objs + 1, emb)
        self.inp = nn.Conv2d(3, base, 3, padding=1)
        chans, L = [base * m for m in mults], len(mults)
        self.enc, self.enc_attn, self.down = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = base
        for i, co in enumerate(chans):
            self.enc.append(ResBlock(c, co, emb))
            self.enc_attn.append(SelfAttn(co) if i == L - 1 else nn.Identity())
            self.down.append(nn.Conv2d(co, co, 3, stride=2, padding=1) if i < L - 1 else nn.Identity())
            c = co
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c, c, emb), SelfAttn(c), ResBlock(c, c, emb)
        self.dec, self.dec_attn, self.up = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(L)):
            co = chans[i]
            self.dec.append(ResBlock(c + co, co, emb))
            self.dec_attn.append(SelfAttn(co) if i == L - 1 else nn.Identity())
            c = co
            self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                         nn.Conv2d(c, c, 3, padding=1)) if i > 0 else nn.Identity())
        self.out_norm, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x, t, color, obj):
        e = self.t_mlp(timestep_embedding(t, self.base)) + self.color_emb(color) + self.obj_emb(obj)
        h, skips = self.inp(x), []
        for blk, at, dn in zip(self.enc, self.enc_attn, self.down):
            h = at(blk(h, e)); skips.append(h); h = dn(h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        for blk, at, up in zip(self.dec, self.dec_attn, self.up):
            h = at(blk(torch.cat([h, skips.pop()], dim=1), e)); h = up(h)
        return self.out(F.silu(self.out_norm(h)))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

net = UNet().to(device)
print("U-Net parameters:", f"{net.count_parameters():,}")
xt = torch.randn(2, 3, RES, RES, device=device)
print("Output shape:", tuple(net(xt, torch.tensor([10, 500], device=device),
                                  torch.tensor([0, 1], device=device), torch.tensor([2, 3], device=device)).shape))
```

    U-Net parameters: 3,302,339
    Output shape: (2, 3, 64, 64)


## 3. Diffusion maths, samplers and training

- **Forward process:** `x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps`
- **Loss:** mean squared error between `eps` and the predicted noise, optionally weighted by min-SNR to balance the timesteps.
- **Sampling:** DDIM with `eta = 0` is deterministic; `eta = 1` behaves like DDPM. Classifier-free guidance mixes the labelled and unlabelled predictions with a scale `w`.


```python
class Diffusion:
    def __init__(self, T=1000, schedule="cosine"):
        self.T, self.schedule = T, schedule
        if schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, T)
        else:
            s = torch.arange(T + 1) / T
            f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
            ab = f / f[0]
            betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.abar = torch.cumprod(1 - betas, dim=0).to(device)

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss_weight(self, t, min_snr_gamma=None):
        if min_snr_gamma is None: return torch.ones_like(t, dtype=torch.float)
        snr = self.abar[t] / (1 - self.abar[t])
        return torch.minimum(snr, torch.full_like(snr, min_snr_gamma)) / snr

class EMA:
    def __init__(self, model, decay=0.995):
        self.decay, self.shadow = decay, copy.deepcopy(model).eval()
        for p in self.shadow.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.lerp_(p, 1 - self.decay)

def predict(model, x, t, color, obj, cfg):
    tt = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
    if cfg == 1.0:
        return model(x, tt, color, obj)
    nc, no = torch.full_like(color, model.n_colors), torch.full_like(obj, model.n_objs)
    e = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([color, nc]), torch.cat([obj, no]))
    ec, eu = e.chunk(2)
    return eu + cfg * (ec - eu)

@torch.no_grad()
def sample(model, diff, color, obj, steps=50, eta=0.0, cfg=3.0, seed=0, keep_every=None):
    model.eval()
    g = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn(len(color), 3, RES, RES, generator=g).to(device)
    ts = torch.linspace(diff.T - 1, 0, steps).long().tolist()
    traj = []
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        ab_t = diff.abar[t]
        ab_p = diff.abar[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        eps = predict(model, x, t, color, obj, cfg)
        x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
        sigma = eta * ((1 - ab_p) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_p).sqrt()
        x = ab_p.sqrt() * x0 + (1 - ab_p - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and t_prev >= 0:
            x = x + sigma * torch.randn(x.shape, generator=g).to(device)
        if keep_every and (i % keep_every == 0 or t_prev < 0):
            traj.append((t, x0.cpu()))
    return (x.clamp(-1, 1).cpu(), traj) if keep_every else x.clamp(-1, 1).cpu()

def show(imgs, titles=None, ncols=8, size=1.6, save=None):
    n = len(imgs); nrows = math.ceil(n / ncols)
    fig, ax = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.15), squeeze=False)
    for k, a in enumerate(ax.ravel()):
        a.axis("off")
        if k < n:
            a.imshow(((imgs[k].permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy())
            if titles: a.set_title(titles[k], fontsize=8)
    plt.tight_layout()
    if save: plt.savefig(save, dpi=200)
    plt.show()
```


```python
class DiffusionTrainer:
    def __init__(self, schedule="cosine", lr=2e-4, batch_size=64, ema_decay=0.995,
                 cond_drop=0.1, min_snr=5.0, warmup=100, base=64):
        self.diff = Diffusion(schedule=schedule)
        self.model = UNet(base=base).to(device)
        self.ema = EMA(self.model, ema_decay)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        self.bs, self.lr, self.warmup = batch_size, lr, warmup
        self.cond_drop, self.min_snr = cond_drop, min_snr
        self.log, self.step, self.total = [], 0, 1

    def lr_at(self):
        if self.step < self.warmup: return self.lr * (self.step + 1) / self.warmup
        p = (self.step - self.warmup) / max(1, self.total - self.warmup)
        return self.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    def batch_loss(self, x0, c, o, t=None, noise=None, drop=True):
        B = x0.size(0)
        t = torch.randint(0, self.diff.T, (B,), device=device) if t is None else t
        noise = torch.randn_like(x0) if noise is None else noise
        if drop:
            m = torch.rand(B, device=device) < self.cond_drop
            c = torch.where(m, torch.full_like(c, self.model.n_colors), c)
            o = torch.where(m, torch.full_like(o, self.model.n_objs), o)
        pred = self.model(self.diff.q_sample(x0, t, noise), t, c, o)
        per = ((pred - noise) ** 2).mean(dim=(1, 2, 3))
        return (per * self.diff.loss_weight(t, self.min_snr)).mean(), per.mean()

    @torch.no_grad()
    def evaluate(self, data, use_ema=True):
        # fixed timesteps and noise, so every evaluation is comparable
        x, c, o = [d.to(device) for d in data]
        g = torch.Generator("cpu").manual_seed(123)
        model = self.ema.shadow if use_ema else self.model
        model.eval(); tot = 0.0
        for k in range(0, len(x), 64):
            xb = x[k:k + 64]
            t = torch.randint(0, self.diff.T, (len(xb),), generator=g).to(device)
            n = torch.randn(xb.shape, generator=g).to(device)
            pred = model(self.diff.q_sample(xb, t, n), t, c[k:k + 64], o[k:k + 64])
            tot += ((pred - n) ** 2).mean().item() * len(xb)
        return tot / len(x)

    def fit(self, train, val, epochs=200, log_every=10):
        x, c, o = [d.to(device) for d in train]
        self.total = epochs * math.ceil(len(x) / self.bs)
        best = float("inf")
        for ep in range(1, epochs + 1):
            self.model.train(); perm = torch.randperm(len(x), device=device); run, k = 0.0, 0
            for i in range(0, len(x), self.bs):
                idx = perm[i:i + self.bs]
                xb = x[idx]
                flip = torch.rand(len(idx), device=device) < 0.5          # horizontal flip augmentation
                xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
                for g_ in self.opt.param_groups: g_["lr"] = self.lr_at()
                loss, raw = self.batch_loss(xb, c[idx], o[idx])
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step(); self.ema.update(self.model); self.step += 1
                run += raw.item(); k += 1
            va = self.evaluate(val)
            self.log.append({"epoch": ep, "train_loss": run / k, "val_loss": va})
            if va < best:
                best, self.best_epoch = va, ep
                self.best_state = copy.deepcopy(self.ema.shadow.state_dict())
            if ep == 1 or ep % log_every == 0 or ep == epochs:
                print(f"Epoch {ep:>3}/{epochs} | train {run/k:.4f} | val (EMA) {va:.4f} | lr {self.lr_at():.2e}")
        self.ema.shadow.load_state_dict(self.best_state)
```

## 4 Train from scratch

Start with `epochs=5` to check the speed, then run the full number. Training saves the best EMA weights by validation loss. A loss of 1.0 would be the score of always predicting zero noise, so the model should end well below that.


```python
set_seed()
tr = DiffusionTrainer(schedule="cosine", min_snr=5.0)
print("Parameters:", f"{tr.model.count_parameters():,}")
t0 = time.time()
tr.fit(split["train"], split["val"], epochs=100)
print(f"Training time: {(time.time() - t0) / 60:.1f} min | best epoch: {tr.best_epoch}")
torch.save(tr.best_state, RUN_DIR / "ch6_unet_best.pt")
```

    Parameters: 3,302,339
    Epoch   1/100 | train 1.1418 | val (EMA) 1.1772 | lr 1.60e-05
    Epoch  10/100 | train 0.3017 | val (EMA) 0.9371 | lr 1.42e-04
    Epoch  20/100 | train 0.1840 | val (EMA) 0.5299 | lr 1.98e-04
    Epoch  30/100 | train 0.1409 | val (EMA) 0.2945 | lr 1.85e-04
    Epoch  40/100 | train 0.1193 | val (EMA) 0.1995 | lr 1.61e-04
    Epoch  50/100 | train 0.1166 | val (EMA) 0.1592 | lr 1.30e-04
    Epoch  60/100 | train 0.1055 | val (EMA) 0.1384 | lr 9.51e-05
    Epoch  70/100 | train 0.0895 | val (EMA) 0.1256 | lr 6.19e-05
    Epoch  80/100 | train 0.0945 | val (EMA) 0.1168 | lr 3.44e-05
    Epoch  90/100 | train 0.0846 | val (EMA) 0.1107 | lr 1.63e-05
    Epoch 100/100 | train 0.1045 | val (EMA) 0.1064 | lr 1.00e-05
    Training time: 13.6 min | best epoch: 100



```python
log = pd.DataFrame(tr.log)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(log.epoch, log.train_loss, label="Train (raw weights)")
ax[0].plot(log.epoch, log.val_loss, label="Validation (EMA weights)")
ax[0].axvline(tr.best_epoch, color="gray", linestyle=":", label="Best epoch")
ax[0].axhline(1.0, color="tab:red", linestyle="--", label="Predict-zero baseline")
ax[0].set_title("Noise-prediction loss"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(log.epoch, log.val_loss, color="tab:green"); ax[1].set_yscale("log")
ax[1].set_title("Validation loss (log scale)"); ax[1].set_xlabel("Epoch"); ax[1].grid(alpha=.3)
fig.text(0.99, 0.01, "\u00A9 Hemant Thapa Copyright 2026", ha="right", va="bottom")
plt.tight_layout(rect=[0, 0.04, 1, 1]); plt.savefig("ch6_training_curves.png", dpi=200); plt.show()

scores = pd.DataFrame([{"Split": k, "Noise MSE (EMA)": round(tr.evaluate(split[k]), 4)} for k in ("train", "val", "test")])
scores.to_csv("ch6_scores.csv", index=False); scores
```


    
![png](output_15_0.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Split</th>
      <th>Noise MSE (EMA)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>train</td>
      <td>0.1022</td>
    </tr>
    <tr>
      <th>1</th>
      <td>val</td>
      <td>0.1064</td>
    </tr>
    <tr>
      <th>2</th>
      <td>test</td>
      <td>0.0959</td>
    </tr>
  </tbody>
</table>
</div>



## 5. Enerate, every colour and object and Advanced options guidance, sampler and steps (inference only, no retraining)


```python
cs = torch.arange(4).repeat_interleave(6).to(device)
os_ = torch.arange(6).repeat(4).to(device)
imgs = sample(tr.ema.shadow, tr.diff, cs, os_, steps=50, eta=0.0, cfg=3.0, seed=7)
show(imgs, [f"{COLORS[c]} {OBJECTS[o]}" for c, o in zip(cs.tolist(), os_.tolist())],
     ncols=6, size=2.0, save="ch6_scratch_samples.png")
# classifier-free guidance scale
cfgs = [1.0, 2.0, 4.0, 7.0]
row = []
for w in cfgs:
    row.append(sample(tr.ema.shadow, tr.diff, torch.tensor([0] * 4).to(device),
                      torch.tensor([0, 1, 2, 3]).to(device), steps=50, cfg=w, seed=3))
show(torch.cat(row), [f"w={w}" for w in cfgs for _ in range(4)], ncols=4, size=2.0, save="ch6_cfg_scale.png")
```


    
![png](output_17_0.png)
    



```python
# sampler (eta) and number of steps, with time per image
rows = []
for eta in (0.0, 1.0):
    for steps in (10, 25, 50, 100):
        t0 = time.time()
        out = sample(tr.ema.shadow, tr.diff, cs[:6], os_[:6], steps=steps, eta=eta, cfg=3.0, seed=11)
        rows.append({"Sampler": "DDIM" if eta == 0 else "DDPM-like", "Steps": steps,
                     "Seconds per image": round((time.time() - t0) / 6, 3)})
        if steps in (10, 50):
            show(out, [f"{rows[-1]['Sampler']} {steps}"] * 6, ncols=6, size=1.6)
pd.DataFrame(rows).to_csv("ch6_sampler_comparison.csv", index=False); pd.DataFrame(rows)
```


    
![png](output_18_0.png)
    



    
![png](output_18_1.png)
    



    
![png](output_18_2.png)
    



    
![png](output_18_3.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Sampler</th>
      <th>Steps</th>
      <th>Seconds per image</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DDIM</td>
      <td>10</td>
      <td>0.094</td>
    </tr>
    <tr>
      <th>1</th>
      <td>DDIM</td>
      <td>25</td>
      <td>0.234</td>
    </tr>
    <tr>
      <th>2</th>
      <td>DDIM</td>
      <td>50</td>
      <td>0.428</td>
    </tr>
    <tr>
      <th>3</th>
      <td>DDIM</td>
      <td>100</td>
      <td>0.832</td>
    </tr>
    <tr>
      <th>4</th>
      <td>DDPM-like</td>
      <td>10</td>
      <td>0.084</td>
    </tr>
    <tr>
      <th>5</th>
      <td>DDPM-like</td>
      <td>25</td>
      <td>0.204</td>
    </tr>
    <tr>
      <th>6</th>
      <td>DDPM-like</td>
      <td>50</td>
      <td>0.421</td>
    </tr>
    <tr>
      <th>7</th>
      <td>DDPM-like</td>
      <td>100</td>
      <td>0.884</td>
    </tr>
  </tbody>
</table>
</div>




```python
# the denoising trajectory (links to the maths: noise to image)
img, traj = sample(tr.ema.shadow, tr.diff, torch.tensor([2]).to(device), torch.tensor([3]).to(device),
                   steps=50, cfg=3.0, seed=5, keep_every=7)
show([x[0] for _, x in traj], [f"t={t}" for t, _ in traj], ncols=len(traj), size=1.7, save="ch6_denoising_steps.png")
```


    
![png](output_19_0.png)
    



```python
# EMA weights against raw weights (same noise, same labels)
for name, m in [("Raw weights", tr.model), ("EMA weights", tr.ema.shadow)]:
    out = sample(m, tr.diff, cs[:6], os_[:6], steps=50, cfg=3.0, seed=9)
    show(out, [name] * 6, ncols=6, size=1.6)
```


    
![png](output_20_0.png)
    



    
![png](output_20_1.png)
    


## 6. Conditioning check

Generated images are compared with the real mean colour of each class. A lower distance means the colour label is followed more closely. Real test images give the reference score.


```python
Xtr, Ctr, _ = split["train"]
class_mean = torch.stack([Xtr[Ctr == k].mean(dim=(0, 2, 3)) for k in range(4)])     # 4 x 3

def colour_distance(images, labels):
    return (images.mean(dim=(2, 3)) - class_mean[labels]).norm(dim=1).mean().item()

Xte, Cte, Ote = split["test"]
rows = [{"Source": "Real test images", "Distance": round(colour_distance(Xte, Cte), 4)}]
for w in (1.0, 3.0, 5.0):
    g_c = torch.arange(4).repeat_interleave(12)
    g_o = torch.arange(6).repeat(8)
    out = sample(tr.ema.shadow, tr.diff, g_c.to(device), g_o.to(device), steps=50, cfg=w, seed=21)
    rows.append({"Source": f"Generated, w={w}", "Distance": round(colour_distance(out, g_c), 4)})
cond = pd.DataFrame(rows); cond.to_csv("ch6_conditioning.csv", index=False); cond
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Source</th>
      <th>Distance</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Real test images</td>
      <td>0.3909</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Generated, w=1.0</td>
      <td>0.3676</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Generated, w=3.0</td>
      <td>0.3484</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Generated, w=5.0</td>
      <td>0.3586</td>
    </tr>
  </tbody>
</table>
</div>



## 7. Fine-tuning the pretrained tiny-sd U-Net with LoRA

LoRA freezes the original weights and trains small low-rank matrices added to the attention projections (the same idea as the Chapter 5 plan). Images are encoded once by the VAE, so training only runs the U-Net. The training prompt adds the trigger word `mystyle`.


```python
# %pip install -U peft
```


```python
from diffusers import DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
```


```python
pipe = load_sd(torch.float32)
unet, vae, tok, te = pipe.unet, pipe.vae, pipe.tokenizer, pipe.text_encoder
noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)

for m in (unet, vae, te): m.requires_grad_(False)

@torch.no_grad()
def encode_images(files, bs=16):
    out = []
    for i in range(0, len(files), bs):
        ims = torch.stack([
            torch.from_numpy(np.array(Image.open(DATA_DIR / f).convert("RGB"), copy=True))
            .permute(2, 0, 1).float() / 127.5 - 1
            for f in files[i:i + bs]
        ]).to(device)
        out.append(vae.encode(ims).latent_dist.sample().cpu() * vae.config.scaling_factor)
    return torch.cat(out)

@torch.no_grad()
def encode_text(prompts):
    ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
              truncation=True, return_tensors="pt").input_ids.to(device)
    return te(ids)[0].cpu()

def split_files(idx): return [meta[i]["file"] for i in idx.tolist()]
def split_prompts(idx): return [meta[i]["prompt"] + ", mystyle" for i in idx.tolist()]

lat = {k: encode_images(split_files(i)) for k, i in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]}
txt = {k: encode_text(split_prompts(i)) for k, i in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]}

print({k: tuple(v.shape) for k, v in lat.items()}, "| text:", tuple(txt["train"].shape))
```


    Loading pipeline components...:   0%|          | 0/5 [00:00<?, ?it/s]



    Loading weights:   0%|          | 0/196 [00:00<?, ?it/s]


    {'train': (432, 4, 32, 32), 'val': (24, 4, 32, 32), 'test': (24, 4, 32, 32)} | text: (432, 77, 768)



```python
# %pip install -U "peft>=0.17.0"
```


```python
@torch.no_grad()
def lora_eval(split_name):
    # fixed timesteps and noise: base and fine-tuned scores are directly comparable
    unet.eval(); g = torch.Generator("cpu").manual_seed(321); tot = 0.0
    L, T_ = lat[split_name], txt[split_name]
    for i in range(0, len(L), 8):
        z, h = L[i:i + 8].to(device), T_[i:i + 8].to(device)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (len(z),), generator=g).to(device)
        n = torch.randn(z.shape, generator=g).to(device)
        pred = unet(noise_sched.add_noise(z, n, t), t, encoder_hidden_states=h).sample
        tot += F.mse_loss(pred, n).item() * len(z)
    return tot / len(L)

base_scores = {k: lora_eval(k) for k in ("val", "test")}
print("BASE tiny-sd | val", round(base_scores["val"], 4), "| test", round(base_scores["test"], 4))

unet.add_adapter(LoraConfig(r=8, lora_alpha=16, init_lora_weights="gaussian",
                            target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
lora_params = [p for p in unet.parameters() if p.requires_grad]
print("Trainable LoRA parameters:", f"{sum(p.numel() for p in lora_params):,}",
      "of", f"{sum(p.numel() for p in unet.parameters()):,}")
```

    BASE tiny-sd | val 0.0903 | test 0.1122
    Trainable LoRA parameters: 863,232 of 324,248,196



```python
set_seed()
opt = torch.optim.AdamW(lora_params, lr=1e-4, weight_decay=0.01)
EPOCHS, BS, best, hist = 5, 8, float("inf"), []
Ltr, Ttr = lat["train"], txt["train"]

for ep in range(1, EPOCHS + 1):
    unet.train(); perm = torch.randperm(len(Ltr)); run, k = 0.0, 0
    for i in range(0, len(perm), BS):
        idx = perm[i:i + BS]
        z, h = Ltr[idx].to(device), Ttr[idx].to(device)
        n = torch.randn_like(z)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (len(z),), device=device)
        pred = unet(noise_sched.add_noise(z, n, t), t, encoder_hidden_states=h).sample
        loss = F.mse_loss(pred, n)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); run += loss.item(); k += 1
    va = lora_eval("val")
    hist.append({"epoch": ep, "train_loss": run / k, "val_loss": va})
    print(f"Epoch {ep} | train {run/k:.4f} | val {va:.4f} (base {base_scores['val']:.4f})")
    if va < best:
        best = va; torch.save(get_peft_model_state_dict(unet), RUN_DIR / "ch6_lora_best.pt")
```

    Epoch 1 | train 0.0768 | val 0.0826 (base 0.0903)
    Epoch 2 | train 0.0607 | val 0.0822 (base 0.0903)
    Epoch 3 | train 0.0679 | val 0.0818 (base 0.0903)
    Epoch 4 | train 0.0670 | val 0.0817 (base 0.0903)
    Epoch 5 | train 0.0671 | val 0.0815 (base 0.0903)



```python
h = pd.DataFrame(hist)
test_lora = lora_eval("test")
res = pd.DataFrame([
    {"Model": "tiny-sd (base)", "Val loss": base_scores["val"], "Test loss": base_scores["test"]},
    {"Model": "tiny-sd + LoRA", "Val loss": best, "Test loss": test_lora}]).round(4)
res.to_csv("ch6_lora_scores.csv", index=False); print(res)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(h.epoch, h.train_loss, marker="o", label="Train"); ax[0].plot(h.epoch, h.val_loss, marker="o", label="Validation")
ax[0].axhline(base_scores["val"], color="gray", linestyle=":", label="Base val loss")
ax[0].set_title("LoRA fine-tuning loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
bars = ax[1].bar(res["Model"], res["Test loss"]); ax[1].bar_label(bars, fmt="%.4f")
ax[1].set_title("Test noise-prediction loss (lower is better)")
fig.text(0.99, 0.01, "\u00A9 Hemant Thapa Copyright 2026", ha="right", va="bottom")
plt.tight_layout(rect=[0, 0.04, 1, 1]); plt.savefig("ch6_lora_results.png", dpi=200); plt.show()
```

                Model  Val loss  Test loss
    0  tiny-sd (base)    0.0903     0.1122
    1  tiny-sd + LoRA    0.0815     0.0968



    
![png](output_30_1.png)
    



```python
# before and after: same prompts and seeds, adapter off and on
test_prompts = ["a red ball, simple flat illustration, plain white background, mystyle",
                "a blue house, simple flat illustration, plain white background, mystyle",
                "a green tree, simple flat illustration, plain white background, mystyle"]
def gen(prompt, seed):
    g = torch.Generator("cpu").manual_seed(seed)
    return pipe(prompt, num_inference_steps=25, guidance_scale=7.5, height=256, width=256, generator=g).images[0]

unet.eval(); rows = {}
unet.disable_adapters(); rows["Base"] = [gen(p, 42 + i) for i, p in enumerate(test_prompts)]
unet.enable_adapters();  rows["LoRA"] = [gen(p, 42 + i) for i, p in enumerate(test_prompts)]

fig, ax = plt.subplots(2, 3, figsize=(10, 7))
for r, (name, ims) in enumerate(rows.items()):
    for c, im in enumerate(ims):
        ax[r, c].imshow(im); ax[r, c].axis("off"); ax[r, c].set_title(f"{name}: {test_prompts[c].split(',')[0]}", fontsize=9)
plt.tight_layout(); plt.savefig("ch6_lora_before_after.png", dpi=200); plt.show()
```


    
![png](output_31_0.png)
    



```python
prompt = (
    "a serene cinematic landscape of a crystal-clear mountain lake, "
    "a small wooden boat floating peacefully on still water, "
    "snow-capped mountains reflected on the lake, "
    "lush green pine forests surrounding the shoreline, "
    "warm golden sunlight, gentle morning mist, "
    "realistic oil painting, beautiful natural colours, "
    "highly detailed, atmospheric lighting, mystyle"
)

unet.eval()
unet.enable_adapters()

img = gen(prompt, 42)

plt.figure(figsize=(7, 7))
plt.imshow(img)
plt.axis("off")
plt.title("Lake and Boat Scenery")
plt.tight_layout()
plt.savefig("lake_boat.png", dpi=200, bbox_inches="tight")
plt.show()
```


    
![png](output_32_0.png)
    



```python
test_prompts = [
    "a peaceful mountain lake with a small wooden boat, snow-capped mountains, pine forests, golden morning sunlight, realistic oil painting, mystyle",
    "a beautiful tropical beach with turquoise water, a wooden sailing boat, palm trees, soft sunset, cinematic landscape, mystyle",
    "a magical waterfall flowing into a crystal-clear lake, surrounded by dense green forest, sunlight rays, realistic nature painting, mystyle",
    "a quiet countryside lake with a small fishing boat, green hills, wildflowers, cloudy blue sky, beautiful landscape painting, mystyle",
    "a stunning alpine lake surrounded by snowy mountains, a wooden boat near the shore, autumn trees, golden reflections, highly detailed, mystyle"
]

unet.eval()
unet.enable_adapters()

for i, prompt in enumerate(test_prompts):
    img = gen(prompt, 42 + i)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"LoRA Scenery {i + 1}")
    plt.tight_layout()
    plt.savefig(f"scenery_{i + 1}.png", dpi=200, bbox_inches="tight")
    plt.show()
```


    
![png](output_33_0.png)
    



    
![png](output_33_1.png)
    



    
![png](output_33_2.png)
    



    
![png](output_33_3.png)
    



    
![png](output_33_4.png)
    



```python
test_prompts = [
    "minimalist modern architecture, a beautiful geometric glass house beside a lake, clean lines, soft neutral colours, elegant composition, architectural illustration, mystyle",

    "a futuristic floating city above the clouds, elegant skyscrapers, glowing blue lights, spectacular sunset, science fiction concept art, highly detailed, mystyle",

    "Japanese zen garden, traditional wooden bridge over a koi pond, cherry blossom trees, carefully arranged stones, peaceful atmosphere, Japanese illustration, mystyle",

    "luxury modern villa surrounded by tropical gardens, infinity swimming pool, mountains in the background, architectural visualization, cinematic lighting, mystyle",

    "abstract geometric landscape poster, mountains, lake, rising sun, layered shapes, minimal composition, vibrant blue, orange and cream palette, contemporary graphic design, mystyle"
]

unet.eval()
unet.enable_adapters()

for i, prompt in enumerate(test_prompts):
    img = gen(prompt, 42 + i)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Design {i + 1}")
    plt.tight_layout()
    plt.savefig(f"design_{i + 1}.png", dpi=200, bbox_inches="tight")
    plt.show()
```


    
![png](output_34_0.png)
    



    
![png](output_34_1.png)
    



    
![png](output_34_2.png)
    



    
![png](output_34_3.png)
    



    
![png](output_34_4.png)
    



```python
test_prompts = [
    "a surreal dreamlike landscape with melting clocks hanging from tree branches, distant mountains, mysterious atmosphere, inspired by Salvador Dali's The Persistence of Memory, surrealist oil painting, mystyle",

    "a beautiful starry night over a peaceful village, swirling luminous blue sky, glowing golden stars, bright crescent moon, expressive brushstrokes, inspired by Vincent van Gogh's The Starry Night, post-impressionist oil painting, mystyle",

    "a woman standing on a wooden bridge overlooking a misty lake, mysterious mountains, soft atmospheric colours, inspired by Claude Monet's impressionist landscape paintings, delicate brushstrokes, mystyle",

    "a dramatic ocean storm with a sailing ship surrounded by enormous crashing waves, dark atmospheric sky, powerful movement, inspired by traditional romantic seascape paintings, dramatic oil painting, mystyle",

    "a peaceful countryside landscape with rolling green hills, a winding river, distant mountains and golden sunlight, inspired by the Renaissance landscape paintings of Leonardo da Vinci, classical oil painting, mystyle"
]

unet.eval()
unet.enable_adapters()

for i, prompt in enumerate(test_prompts):
    img = gen(prompt, 42 + i)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Famous Painting Style {i + 1}")
    plt.tight_layout()
    plt.savefig(f"famous_painting_{i + 1}.png", dpi=200, bbox_inches="tight")
    plt.show()
```


    
![png](output_35_0.png)
    



    
![png](output_35_1.png)
    



    
![png](output_35_2.png)
    



    
![png](output_35_3.png)
    



    
![png](output_35_4.png)
    



```python
test_prompts = [
    "a beautiful young woman with delicate facial features, mysterious gentle smile, flowing dark hair, elegant Renaissance clothing, soft atmospheric background, inspired by Leonardo da Vinci's Mona Lisa, classical oil painting, mystyle",

    "a handsome young man with intense expressive eyes, realistic facial features, dramatic lighting, dark background, inspired by Rembrandt's classical portrait paintings, rich oil painting textures, mystyle",

    "an elegant woman with flowing red hair, pale complexion, thoughtful expression, surrounded by golden decorative patterns and flowers, inspired by Gustav Klimt's portrait paintings, art nouveau, mystyle",

    "a striking male portrait with expressive eyes, bold facial brushstrokes, vivid blue and golden yellow colours, textured background, inspired by Vincent van Gogh's self-portraits, post-impressionist oil painting, mystyle",

    "a beautiful woman with symmetrical facial features, calm expression, natural skin tones, soft flowing hair, delicate Renaissance clothing, dramatic chiaroscuro lighting, classical museum-quality oil portrait, mystyle"
]

unet.eval()
unet.enable_adapters()

for i, prompt in enumerate(test_prompts):
    img = gen(prompt, 42 + i)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Portrait Study {i + 1}")
    plt.tight_layout()
    plt.savefig(f"portrait_{i + 1}.png", dpi=200, bbox_inches="tight")
    plt.show()
```


    
![png](output_36_0.png)
    



    
![png](output_36_1.png)
    



    
![png](output_36_2.png)
    



    
![png](output_36_3.png)
    



    
![png](output_36_4.png)
    


## 8. Limitations

- The from-scratch model reuses the attention of Chapter 1 and the training discipline of Chapters 3 and 4 (train/validation/test, best checkpoint, fixed evaluation noise).
- Advanced options tested: cosine schedule, min-SNR weighting, EMA, classifier-free guidance, DDIM and DDPM-like sampling, step-count trade-off, LoRA.
- **Limitations:** about 480 images from one generator; one seed per experiment; the colour-distance check is a coarse proxy, not FID; LoRA is evaluated on images made by the base model, so a lower loss shows adaptation to that style only.
