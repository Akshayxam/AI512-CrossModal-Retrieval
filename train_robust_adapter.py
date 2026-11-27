import os, glob, random
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import open_clip
from huggingface_hub import hf_hub_download
from scipy.stats import spearmanr

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load and FREEZE RemoteCLIP
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
ckpt_path = hf_hub_download(repo_id="chendelong/RemoteCLIP", filename="RemoteCLIP-ViT-B-32.pt", cache_dir="./checkpoints")
model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
model = model.to(device).eval()
for p in model.parameters():
    p.requires_grad = False

# 2. Synthetic Cloud & Noise Perturbation
def add_perturbation(img, mode="random"):
    if mode == "random":
        mode = random.choice(["cloud", "noise", "both"])
    arr = np.array(img).astype(np.float32)

    if mode in ("cloud", "both"):
        h, w, _ = arr.shape
        mask = np.zeros((h, w, 1), dtype=np.float32)
        y0, x0 = random.randint(0, h // 3), random.randint(0, w // 3)
        mask[y0:y0 + int(h * 0.55), x0:x0 + int(w * 0.55), :] = random.uniform(0.4, 0.65)
        arr = arr * (1 - mask) + 255.0 * mask

    if mode in ("noise", "both"):
        arr = arr + np.random.normal(0, random.uniform(15, 30), arr.shape)

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if mode in ("cloud", "both"):
        out = out.filter(ImageFilter.GaussianBlur(radius=1))
    return out

# 3. Dataset (no labels needed -> preserves zero-shot generalisation)
class RobustnessDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return preprocess(img), preprocess(add_perturbation(img, "random"))

all_paths = glob.glob("/content/data/doab_tiles/EuroSAT_RGB/*/*.jpg")
random.seed(42)
random.shuffle(all_paths)
train_paths = all_paths[:1500]
test_paths = all_paths[1500:1800]

train_loader = DataLoader(RobustnessDataset(train_paths), batch_size=64, shuffle=True, num_workers=2)

# 4. Lightweight Residual Adapter (starts as identity so zero-shot isn't broken)
class RobustnessAdapter(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.normalize(x + self.net(x), dim=-1)

adapter = RobustnessAdapter(dim=512).to(device)
optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)

# 5. Train for 5 epochs
print("Training Robustness Adapter...")
for epoch in range(5):
    total_loss = 0.0
    for clean_imgs, pert_imgs in train_loader:
        clean_imgs, pert_imgs = clean_imgs.to(device), pert_imgs.to(device)
        with torch.no_grad():
            clean_emb = F.normalize(model.encode_image(clean_imgs), dim=-1)
            pert_emb = F.normalize(model.encode_image(pert_imgs), dim=-1)

        # Pull perturbed -> clean, and keep clean -> clean
        adapted_pert = adapter(pert_emb)
        adapted_clean = adapter(clean_emb)

        loss_robust = (1 - (adapted_pert * clean_emb).sum(dim=-1)).mean()
        loss_preserve = (1 - (adapted_clean * clean_emb).sum(dim=-1)).mean()
        loss = loss_robust + 0.5 * loss_preserve

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(train_loader):.4f}")

torch.save(adapter.state_dict(), "robust_adapter.pt")
print("Saved trained adapter to robust_adapter.pt")
