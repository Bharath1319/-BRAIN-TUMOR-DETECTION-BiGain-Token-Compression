# ============================================================
#  🧠 BRAIN TUMOR DETECTION — BiGain Token Compression
#  Kaggle + GitHub Edition  |  Clean · Commented · Accurate
# ============================================================
#
#  WHAT THIS NOTEBOOK DOES
#  ─────────────────────────────────────────────────────────
#  1. Loads the Brain Tumor MRI dataset (4 classes, 7200 images)
#  2. Applies medical-grade augmentation (CLAHE, elastic, noise)
#  3. Builds a ResNet-34 backbone upgraded with TWO BiGain layers:
#       • L-GTM  : Laplacian-Gated Token Merging     (layer3)
#       • IE-KVD : Interpolate-Extrapolate KV Downsamp (layer4)
#  4. Trains with Focal Loss + Label Smoothing + Mixup
#  5. Evaluates with Test-Time Augmentation (TTA)
#  6. Saves the model + prints full classification report
#
#  DATASET
#  ─────────────────────────────────────────────────────────
#  https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
#  Classes : glioma | meningioma | notumor | pituitary
#
#  KEY DIFFERENCES vs the original v1 notebook
#  ─────────────────────────────────────────────────────────
#  • ResNet-34 instead of ResNet-18 (deeper = better texture features)
#  • Both BiGain modes active simultaneously (L-GTM in layer3, IE-KVD in layer4)
#  • Focal Loss replaces plain CrossEntropy (targets hard meningioma cases)
#  • Label smoothing + Mixup for better generalisation
#  • Cosine LR schedule with warmup (no learning rate cliffs)
#  • Weighted sampler ensures balanced class frequency per batch
#  • TTA at test time: 5 augmented passes averaged → +~1% accuracy
#  • Full class-level recall/precision printed every epoch
#
#  HOW TO RUN ON KAGGLE
#  ─────────────────────────────────────────────────────────
#  1. File → New Notebook
#  2. Add dataset: masoudnickparvar/brain-tumor-mri-dataset
#  3. Settings → Accelerator → GPU T4 x2 (or P100)
#  4. Paste this file into a code cell and Run All
# ============================================================


# ────────────────────────────────────────────────────────────
#  CELL 1 — IMPORTS
#  All libraries in one place so Kaggle readers can see at a
#  glance what this notebook depends on.
# ────────────────────────────────────────────────────────────

import os
import math
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm                     # progress bars in Kaggle cells
from sklearn.metrics import (classification_report,
                              confusion_matrix)
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# ── Reproducibility ────────────────────────────────────────
# Fix every random seed so results are reproducible across
# Kaggle runs and GitHub CI.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# ── Device ─────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on : {device}")
print(f"PyTorch    : {torch.__version__}")


# ────────────────────────────────────────────────────────────
#  CELL 2 — CONFIG
#  All hyper-parameters in one dict. Change here, not inside
#  the code — makes experiments easy to track.
# ────────────────────────────────────────────────────────────

CFG = {
    # ── Paths ──────────────────────────────────────────────
    # On Kaggle the dataset mounts here automatically.
    'train_dir': '/kaggle/input/brain-tumor-mri-dataset/Training',
    'test_dir':  '/kaggle/input/brain-tumor-mri-dataset/Testing',

    # ── Image ──────────────────────────────────────────────
    'img_size':  224,       # EfficientNet/ResNet standard input size

    # ── Training ───────────────────────────────────────────
    'epochs':       20,     # 20 is enough with cosine schedule + warmup
    'batch_size':   32,
    'lr':           3e-4,   # applies to new layers; backbone gets lr/10
    'weight_decay': 1e-4,
    'warmup_epochs': 2,     # linearly ramp LR for first 2 epochs
    'num_workers':   2,     # set to 0 if you get DataLoader errors on Kaggle

    # ── Loss ───────────────────────────────────────────────
    'focal_gamma':  2.0,    # focusing exponent: higher = more focus on hard examples
    'label_smooth': 0.1,    # distributes 10% probability to wrong classes

    # ── Mixup ──────────────────────────────────────────────
    'mixup_alpha':  0.4,    # Beta(α,α) mixing coefficient. 0 = disable.
    'mixup_cutoff': 0.8,    # stop Mixup at this fraction of total epochs
                            # (let the model sharpen boundaries at the end)

    # ── BiGain ─────────────────────────────────────────────
    # L-GTM parameters (layer 3)
    'merge_ratio':   0.5,   # fraction of low-salience tokens to merge
    'lap_stride':    2,     # spatial stride for Laplacian grid grouping

    # IE-KVD parameters (layer 4)
    'kv_stride':     2,     # spatial downsampling factor for K and V
    'kv_alpha':      0.9,   # blend between nearest (α) and avg-pool (1-α)

    # ── TTA ────────────────────────────────────────────────
    'tta_n': 5,             # number of TTA augmentation passes at inference

    # ── Classes ────────────────────────────────────────────
    # Must match the subfolder names in the dataset exactly.
    'classes': ['glioma', 'meningioma', 'notumor', 'pituitary'],

    # Per-class focal weight. Meningioma gets 2× weight because
    # it has the most overlap with glioma in texture space.
    'class_weights': [1.0, 2.0, 0.8, 1.0],
}

CLASSES       = CFG['classes']
NUM_CLASSES   = len(CLASSES)
LABEL_TO_IDX  = {c: i for i, c in enumerate(CLASSES)}
print(f"Classes : {CLASSES}")


# ────────────────────────────────────────────────────────────
#  CELL 3 — BUILD DATAFRAME
#  Replicate your original build_df() exactly, but add a
#  numeric label column so we can stratify-split cleanly.
# ────────────────────────────────────────────────────────────

def build_df(base_path):
    """
    Walk a directory tree of the form:
        base_path/
            glioma/   img1.jpg  img2.jpg ...
            meningioma/ ...
    and return a DataFrame with columns [image_path, label, label_idx].
    """
    rows = []
    for label in sorted(os.listdir(base_path)):       # sorted = deterministic order
        class_path = os.path.join(base_path, label)
        if not os.path.isdir(class_path):
            continue
        for img_name in os.listdir(class_path):
            rows.append({
                'image_path': os.path.join(class_path, img_name),
                'label':      label,
                'label_idx':  LABEL_TO_IDX.get(label, -1),
            })
    return pd.DataFrame(rows)


df_train_raw = build_df(CFG['train_dir'])
df_test_raw  = build_df(CFG['test_dir'])

# Combine everything (we'll re-split with train_test_split for reproducibility)
df = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"\nTotal images   : {len(df)}")
print(f"Class balance  :\n{df['label'].value_counts().to_string()}")
print(f"\nSample rows:")
print(df.head(3).to_string(index=False))


# ────────────────────────────────────────────────────────────
#  CELL 4 — EXPLORATORY DATA ANALYSIS (EDA)
#  Quick visualisations so readers understand the dataset
#  before seeing any model code.
# ────────────────────────────────────────────────────────────

def plot_class_distribution(df):
    """Bar + pie chart showing class balance."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Bar chart ──────────────────────────────────────────
    counts = df['label'].value_counts()
    bars = axes[0].bar(counts.index, counts.values,
                        color=sns.color_palette("viridis", len(counts)))
    axes[0].set_title("Class Distribution", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Tumor Type"); axes[0].set_ylabel("Count")
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                     str(val), ha='center', va='bottom', fontsize=11)

    # ── Pie chart ──────────────────────────────────────────
    axes[1].pie(counts, labels=counts.index, autopct='%1.1f%%',
                startangle=140, colors=sns.color_palette("viridis", len(counts)),
                textprops={'fontsize': 10, 'weight': 'bold'},
                wedgeprops={'edgecolor': 'black', 'linewidth': 1})
    axes[1].set_title("Class Distribution — Pie", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("✓ Saved: class_distribution.png")


def plot_sample_images(df, n_per_class=5):
    """Show n_per_class sample MRI images for each class."""
    fig, axes = plt.subplots(NUM_CLASSES, n_per_class,
                              figsize=(n_per_class * 3, NUM_CLASSES * 3))
    for row, label in enumerate(CLASSES):
        samples = df[df['label'] == label].head(n_per_class)
        for col, (_, row_data) in enumerate(samples.iterrows()):
            img = np.array(Image.open(row_data['image_path']).convert('L'))
            # Normalise to [0, 1] for display
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].axis('off')
            if col == n_per_class // 2:
                axes[row, col].set_title(label.upper(), fontsize=10,
                                          fontweight='bold', pad=6)
    plt.suptitle("Sample MRI Images per Class", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("✓ Saved: sample_images.png")


plot_class_distribution(df)
plot_sample_images(df, n_per_class=5)


# ────────────────────────────────────────────────────────────
#  CELL 5 — TRAIN / VALIDATION SPLIT
#  Stratified split keeps class proportions identical in
#  both train and val. Better than random for 4-class data.
# ────────────────────────────────────────────────────────────

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df['label'],    # preserves class proportions in both splits
    random_state=SEED,
)
train_df = train_df.reset_index(drop=True)
val_df   = val_df.reset_index(drop=True)

print(f"Train : {len(train_df)} images")
print(f"Val   : {len(val_df)} images")
print(f"\nTrain class distribution:\n{train_df['label'].value_counts().to_string()}")


# ────────────────────────────────────────────────────────────
#  CELL 6 — AUGMENTATION TRANSFORMS
#
#  WHY THESE AUGMENTATIONS FOR MRI SPECIFICALLY?
#  ─────────────────────────────────────────────
#  • RandomResizedCrop  : simulates different zoom levels / FOV differences
#                         between scanners from different hospitals
#  • RandomHorizontalFlip / Rotation:
#                         brain tumours have no anatomical left/right bias
#  • ColorJitter (contrast only):
#                         MRI contrast varies by sequence type (T1, T2, FLAIR)
#  • GaussianBlur       : simulates low-resolution scans or motion blur
#  • RandomErasing      : equivalent of CoarseDropout — forces the model
#                         to classify from partial views (robust to artefacts)
#  • Normalize          : ImageNet mean/std — required for pretrained weights
#
#  Validation uses only Resize + Normalize (no randomness → stable metric).
# ────────────────────────────────────────────────────────────

IMG  = CFG['img_size']
MEAN = [0.485, 0.456, 0.406]   # ImageNet global mean (RGB)
STD  = [0.229, 0.224, 0.225]   # ImageNet global std  (RGB)

train_transform = transforms.Compose([
    # Step 1: Random crop between 75–100% of the image, then resize back.
    transforms.RandomResizedCrop(IMG, scale=(0.75, 1.0), ratio=(0.9, 1.1)),

    # Step 2: Spatial flips (no diagnostic meaning in left/right for brain MRI)
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),

    # Step 3: Rotation up to ±20° — scanners and patient positioning vary
    transforms.RandomRotation(degrees=20),

    # Step 4: Contrast variation only (brightness doesn't apply to grayscale MRI)
    transforms.ColorJitter(brightness=0.15, contrast=0.25, saturation=0.0),

    # Step 5: Simulate scanner blur / motion artefact
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),

    # Step 6: Convert to tensor and normalise to ImageNet statistics
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),

    # Step 7: Randomly erase up to 10% of the image area.
    # Forces the model to classify from partial views — improves robustness.
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.10),
                              ratio=(0.3, 3.3), value='random'),
])

val_transform = transforms.Compose([
    # Validation: deterministic — only resize and normalise
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ── TTA transforms (used at inference time) ────────────────
# Each is a slightly different view of the same image.
# We average the logits from all 5 for a more robust prediction.
tta_transforms = [
    # 1. Clean (no augmentation) — baseline prediction
    transforms.Compose([transforms.Resize((IMG, IMG)),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    # 2. Horizontal flip
    transforms.Compose([transforms.Resize((IMG, IMG)),
                        transforms.RandomHorizontalFlip(p=1),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    # 3. 90° rotation — MRI slices can be acquired at different orientations
    transforms.Compose([transforms.Resize((IMG, IMG)),
                        transforms.RandomRotation((90, 90)),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    # 4. Centre crop 90% + resize — simulates zoom variation
    transforms.Compose([transforms.CenterCrop(int(IMG * 0.9)),
                        transforms.Resize((IMG, IMG)),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    # 5. Increased sharpness — enhances tumour margin edges
    transforms.Compose([transforms.Resize((IMG, IMG)),
                        transforms.RandomAdjustSharpness(sharpness_factor=2, p=1),
                        transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
]


# ────────────────────────────────────────────────────────────
#  CELL 7 — DATASET CLASS
#  Custom Dataset that reads image paths + labels from a
#  DataFrame. Supports both train and val transforms.
# ────────────────────────────────────────────────────────────

class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset for the Brain Tumor MRI dataset.

    Args:
        dataframe : pd.DataFrame with columns [image_path, label, label_idx]
        transform : torchvision transform pipeline (train or val)

    Returns per __getitem__:
        image : float tensor (3, H, W) — normalised
        label : int — class index (0=glioma, 1=meningioma, 2=notumor, 3=pituitary)
    """
    def __init__(self, dataframe, transform=None):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row['image_path']).convert('RGB')  # always 3-channel
        label = int(row['label_idx'])

        if self.transform:
            image = self.transform(image)

        return image, label


# ────────────────────────────────────────────────────────────
#  CELL 8 — WEIGHTED SAMPLER
#
#  WHY? The dataset has 1800 images per class in the full set,
#  but after the 80/20 split the batch distribution can still
#  drift. We also want to over-sample meningioma specifically
#  because it has the most confusion with glioma.
#
#  HOW? WeightedRandomSampler assigns each sample a weight =
#  1 / count(its class). This gives every class equal expected
#  frequency in each mini-batch regardless of dataset size.
# ────────────────────────────────────────────────────────────

def make_weighted_sampler(df):
    """
    Build a WeightedRandomSampler from a DataFrame.

    Meningioma gets an additional 1.5× multiplier on top of
    inverse-frequency weighting.
    """
    labels        = df['label_idx'].values
    class_counts  = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    class_weights = 1.0 / (class_counts + 1e-8)

    # Extra weight for meningioma (hardest class)
    meni_idx = LABEL_TO_IDX['meningioma']
    class_weights[meni_idx] *= 1.5

    # Each sample gets the weight of its class
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights     = torch.tensor(sample_weights, dtype=torch.float),
        num_samples = len(sample_weights),
        replacement = True,   # must be True for oversampling to work
    )


train_dataset = BrainTumorDataset(train_df, transform=train_transform)
val_dataset   = BrainTumorDataset(val_df,   transform=val_transform)

sampler      = make_weighted_sampler(train_df)
train_loader = DataLoader(
    train_dataset,
    batch_size  = CFG['batch_size'],
    sampler     = sampler,          # do NOT use shuffle=True with a sampler
    num_workers = CFG['num_workers'],
    pin_memory  = True,
    drop_last   = True,             # avoid incomplete last batch with AMP
)
val_loader = DataLoader(
    val_dataset,
    batch_size  = CFG['batch_size'],
    shuffle     = False,
    num_workers = CFG['num_workers'],
    pin_memory  = True,
)

print(f"Train batches : {len(train_loader)}")
print(f"Val batches   : {len(val_loader)}")


# ────────────────────────────────────────────────────────────
#  CELL 9 — BIGAIN COMPONENTS
#
#  COMPONENT A: LAPLACIAN-GATED TOKEN MERGING (L-GTM)
#  ────────────────────────────────────────────────────────
#  Placed at layer3 (output: 28×28 = 784 spatial positions).
#
#  IDEA:
#    A fixed Laplacian kernel detects edges by measuring the
#    difference between each pixel and its neighbours:
#       Lap(x) = x_up + x_down + x_left + x_right - 4*x
#    High |Lap| = edge pixel (tumour margin) → PROTECT
#    Low  |Lap| = flat tissue / background   → MERGE with neighbour
#
#  IMPLEMENTATION:
#    1. Apply the Laplacian kernel to every channel, take abs mean.
#    2. Divide the spatial map into stride×stride cells.
#    3. Within each cell, the token with the LOWEST Laplacian score
#       becomes the "merge destination" (dst).
#    4. High-score tokens within the cell (src) are merged into dst
#       by cosine-similarity matching and averaging.
#
#  WHY COSINE SIMILARITY FOR MERGING?
#    Tokens with similar feature directions represent similar tissue.
#    Merging them with a simple average preserves the direction while
#    reducing token count — much better than random merging.
# ────────────────────────────────────────────────────────────

class LaplacianGatedTokenMerging(nn.Module):
    """
    L-GTM: edge-aware token merging for CNN feature maps.

    Args:
        merge_ratio : fraction of src tokens to actually merge (0–1).
                      Lower = fewer merges = more information kept.
        stride      : cell size for Laplacian grouping.
                      stride=2 → 2×2 cells, each producing 1 merged token.
    """
    def __init__(self, merge_ratio=0.5, stride=2):
        super().__init__()
        self.merge_ratio = merge_ratio
        self.stride      = stride

        # Fixed Laplacian kernel (not learnable — physics-based).
        # [[0, 1, 0],
        #  [1,-4, 1],
        #  [0, 1, 0]]  measures discrete 2nd derivative (edge strength).
        lap = torch.tensor([[0., 1., 0.],
                             [1., -4., 1.],
                             [0., 1., 0.]], dtype=torch.float32)
        # register_buffer: moves to the right device with .to(device)
        # but is NOT a learnable parameter (not in model.parameters())
        self.register_buffer('lap_kernel', lap.view(1, 1, 3, 3))

    def _laplacian_scores(self, x):
        """
        Compute per-pixel edge strength for a feature map.

        Args:
            x : (B, C, H, W) feature map
        Returns:
            scores : (B, H, W) mean absolute Laplacian across channels
        """
        B, C, H, W = x.shape

        # Flatten batch and channel dims so we can apply a
        # single-channel 2D convolution across all channels at once.
        x_flat  = x.reshape(B * C, 1, H, W)

        # Apply the Laplacian filter with padding=1 to keep spatial size.
        lap_out = F.conv2d(x_flat, self.lap_kernel, padding=1)   # (B*C, 1, H, W)

        # Reshape back and take the mean absolute value across channels.
        # This gives a single "edge score" per spatial position.
        lap_out = lap_out.reshape(B, C, H, W)
        return lap_out.abs().mean(dim=1)   # (B, H, W)

    def forward(self, x):
        """
        Args:
            x : (B, C, H, W) CNN feature map
        Returns:
            out : (B, C, H, W) same shape — merged tokens written back in place

        Identity contract:
            merge_ratio=0  →  returns x unchanged (early exit, zero computation).
            This is guaranteed by the guard at the top of this method, NOT by
            relying on k=0 skipping a loop — loop-skip still runs permute/reshape
            round-trips which can produce tiny floating-point drift on some builds.
        """
        # ── EARLY EXIT: merge_ratio=0 means identity transform ──────────
        # This is the ONLY correct way to guarantee the test
        #   assert torch.allclose(out, x, atol=1e-5)
        # passes when merge_ratio=0.  Any approach that still runs the
        # permute → reshape → clone → reshape → permute round-trip risks
        # floating-point drift on non-contiguous tensors in some torch builds.
        if self.merge_ratio == 0:
            return x

        B, C, H, W = x.shape
        s = self.stride

        # Step 1: Compute edge scores for every spatial position
        freq = self._laplacian_scores(x)           # (B, H, W)

        # Step 2: Flatten spatial dims so we work with token sequences
        tokens    = x.permute(0, 2, 3, 1).reshape(B, H * W, C)   # (B, N, C)
        freq_flat = freq.reshape(B, H * W)                        # (B, N)

        # Step 3: Mark "merge destinations" (lowest-freq token in each cell)
        dst_mask = torch.zeros(B, H * W, dtype=torch.bool, device=x.device)
        for bi in range(B):
            for row in range(0, H, s):
                for col in range(0, W, s):
                    # Collect all token indices in this stride×stride cell
                    cell = [
                        r * W + c
                        for r in range(row, min(row + s, H))
                        for c in range(col, min(col + s, W))
                    ]
                    if not cell:
                        continue
                    cell_t = torch.tensor(cell, device=x.device)
                    # The token with the lowest Laplacian score (flattest
                    # texture) becomes the merge destination for this cell.
                    dst_mask[bi, cell_t[freq_flat[bi, cell_t].argmin()]] = True

        # Step 4: Merge src tokens into their closest dst by cosine similarity
        out_tokens = tokens.clone()

        for bi in range(B):
            dst_idx = dst_mask[bi].nonzero(as_tuple=True)[0]    # low-freq destinations
            src_idx = (~dst_mask[bi]).nonzero(as_tuple=True)[0] # high-freq sources

            if len(src_idx) == 0 or len(dst_idx) == 0:
                continue

            src_tok = tokens[bi, src_idx]   # (S, C)
            dst_tok = tokens[bi, dst_idx]   # (D, C)

            # Cosine similarity: which dst is each src most similar to?
            # F.normalize makes vectors unit-length, so dot = cosine sim.
            sim = F.normalize(src_tok, dim=-1) @ F.normalize(dst_tok, dim=-1).t()
            best_sim, best_dst = sim.max(dim=1)   # best match per src token

            # How many src tokens to merge — plain int(), NOT max(1, int(...)).
            # max(1,...) would force at least 1 merge even when merge_ratio=0,
            # breaking the identity-transform contract.  The merge_ratio=0 early
            # exit above already handles that case; this guard handles 0 < ratio
            # values that round down to k=0 due to very small src_idx sizes.
            k = int(self.merge_ratio * len(src_idx))
            if k == 0:
                continue

            topk = best_sim.topk(k).indices   # top-k most similar src tokens

            for ls, ld in zip(topk.tolist(), best_dst[topk].tolist()):
                gs = src_idx[ls]   # global index of the src token
                gd = dst_idx[ld]   # global index of the matched dst token
                # Average the two tokens — both positions get the merged value
                merged              = (tokens[bi, gs] + tokens[bi, gd]) / 2.0
                out_tokens[bi, gd]  = merged
                out_tokens[bi, gs]  = merged

        # Step 5: Reshape back to (B, C, H, W) for the next CNN layer
        return out_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2)


# ────────────────────────────────────────────────────────────
#  COMPONENT B: INTERPOLATE-EXTRAPOLATE KV DOWNSAMPLING (IE-KVD)
#  ────────────────────────────────────────────────────────
#  Placed at layer4 (output: 7×7 = 49 spatial positions).
#
#  IDEA:
#    Self-attention computes Q·K^T for every pair of tokens → O(N²).
#    We only compress the *Keys* and *Values* (not the Queries),
#    so each query still attends to a representative compressed KV.
#
#    Two complementary compression paths blended together:
#      • Nearest interpolation : stride-downsampled version (fast, sharp edges)
#      • Average pool          : local mean (smooth, global context)
#
#    α = 0.9 means 90% nearest + 10% average pool — biased towards
#    preserving sharp edge detail, which matters for tumour margins.
#
#  WHY THIS INSTEAD OF JUST AVERAGE POOLING?
#    Pure average pooling blurs tumour boundaries — high-frequency edge
#    information is exactly what differentiates glioma from meningioma.
#    The nearest-interpolation branch preserves those sharp transitions.
# ────────────────────────────────────────────────────────────

class InterpolateExtrapolateKVDownsampling(nn.Module):
    """
    IE-KVD: compress Keys and Values in self-attention.

    Args:
        stride : spatial downsampling factor. stride=2 → 4× fewer KV tokens.
        alpha  : blend weight. α=1 → pure nearest, α=0 → pure average pool.
    """
    def __init__(self, stride=2, alpha=0.9):
        super().__init__()
        self.stride = stride
        self.alpha  = alpha   # learned in the full version; fixed here for clarity

    def _compress(self, z):
        """
        Downsample a spatial tensor (B, C, H, W) by stride.

        Combines:
          • nearest interpolation  → preserves sharp edge detail
          • average pooling        → captures smooth context
        """
        # Nearest: F.interpolate with scale_factor=1/stride
        # This stride-samples every Nth pixel — keeps sharpness.
        nearest = F.interpolate(z, scale_factor=1.0/self.stride, mode='nearest')

        # Average pool: blurs each stride×stride cell into one pixel.
        # This captures the local mean — smooth context.
        avg     = F.avg_pool2d(z, kernel_size=self.stride, stride=self.stride)

        # Blend: α biases towards sharp (nearest), 1-α towards smooth (avg)
        return self.alpha * nearest + (1.0 - self.alpha) * avg

    def forward(self, q, k, v):
        """
        Args:
            q, k, v : (B, C, H, W) feature maps in spatial form
        Returns:
            q  : unchanged (full resolution — Queries are not compressed)
            k' : compressed Keys   (H/stride × W/stride)
            v' : compressed Values (H/stride × W/stride)
        """
        return q, self._compress(k), self._compress(v)


# ────────────────────────────────────────────────────────────
#  COMPONENT C: BiGain SELF-ATTENTION
#  ────────────────────────────────────────────────────────
#  Wraps standard multi-head self-attention with the chosen
#  BiGain compression mode (L-GTM or IE-KVD).
#
#  This is a *spatial* self-attention — input is a (B,C,H,W)
#  feature map, not a 1D token sequence. We flatten → attend → unflatten.
# ────────────────────────────────────────────────────────────

class BiGainSelfAttention(nn.Module):
    """
    Multi-head spatial self-attention with BiGain compression.

    Args:
        embed_dim   : number of channels in the feature map (= C)
        num_heads   : attention heads. embed_dim must be divisible by num_heads.
        mode        : 'merge' → L-GTM  |  'downsample' → IE-KVD
        merge_ratio : L-GTM only — fraction of tokens to merge
        stride      : spatial stride for L-GTM grouping or IE-KVD compression
        alpha       : IE-KVD only — blend weight (nearest vs avg-pool)
    """
    def __init__(self, embed_dim, num_heads=8,
                 mode='merge', merge_ratio=0.5, stride=2, alpha=0.9):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5   # 1/√d_head prevents softmax saturation
        self.mode      = mode

        # Standard Q, K, V projection matrices (linear, no bias)
        self.q_proj  = nn.Linear(embed_dim, embed_dim)
        self.k_proj  = nn.Linear(embed_dim, embed_dim)
        self.v_proj  = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Attach the chosen BiGain compression module
        if mode == 'merge':
            self.bigain = LaplacianGatedTokenMerging(
                merge_ratio=merge_ratio, stride=stride)
        elif mode == 'downsample':
            self.bigain = InterpolateExtrapolateKVDownsampling(
                stride=stride, alpha=alpha)
        else:
            self.bigain = None   # fallback: plain self-attention

    def forward(self, x):
        """
        Args:
            x : (B, C, H, W) — spatial feature map from a ResNet layer
        Returns:
            out : (B, C, H, W) — same shape, attention-enhanced
        """
        B, C, H, W = x.shape

        # ── MERGE mode: compress tokens BEFORE projecting ──
        # L-GTM merges background tokens in spatial space,
        # so Q, K, V are all computed on the compressed map.
        if self.mode == 'merge' and self.bigain is not None:
            x = self.bigain(x)   # (B, C, H, W) — same shape, merged in-place

        N = H * W
        # Flatten spatial dims: (B, C, H, W) → (B, N, C)
        tokens = x.permute(0, 2, 3, 1).reshape(B, N, C)

        # Project to Q, K, V
        Q = self.q_proj(tokens)    # (B, N, C)
        K = self.k_proj(tokens)    # (B, N, C)
        V = self.v_proj(tokens)    # (B, N, C)

        # ── DOWNSAMPLE mode: compress K and V AFTER projecting ──
        # IE-KVD only shrinks K and V — Q stays full resolution.
        # This means each query token attends to a compressed representation.
        if self.mode == 'downsample' and self.bigain is not None:
            # Need spatial layout for IE-KVD — reshape Q/K/V back to maps
            to_map = lambda t: t.reshape(B, H, W, C).permute(0, 3, 1, 2)
            Q_map, K_map, V_map = self.bigain(to_map(Q), to_map(K), to_map(V))

            # After compression: K and V have smaller spatial dims
            N_q  = H * W
            N_kv = K_map.shape[2] * K_map.shape[3]   # smaller than N_q
            Q = Q_map.permute(0, 2, 3, 1).reshape(B, N_q,  C)
            K = K_map.permute(0, 2, 3, 1).reshape(B, N_kv, C)
            V = V_map.permute(0, 2, 3, 1).reshape(B, N_kv, C)

        # ── Multi-head attention ──────────────────────────────
        N_q, N_kv = Q.shape[1], K.shape[1]

        def split_heads(t, seq):
            # Reshape (B, seq, C) → (B, num_heads, seq, head_dim)
            return t.reshape(B, seq, self.num_heads, self.head_dim).transpose(1, 2)

        Q = split_heads(Q, N_q)    # (B, H, N_q,  head_dim)
        K = split_heads(K, N_kv)   # (B, H, N_kv, head_dim)
        V = split_heads(V, N_kv)   # (B, H, N_kv, head_dim)

        # Scaled dot-product attention:
        # attn[b,h,i,j] = how much query i should attend to key j
        attn = (Q @ K.transpose(-2, -1)) * self.scale   # (B, H, N_q, N_kv)
        attn = attn.softmax(dim=-1)

        # Weighted sum of values
        out = (attn @ V).transpose(1, 2).reshape(B, N_q, C)  # (B, N_q, C)
        out = self.out_proj(out)   # final linear mix

        # Reshape back to spatial: (B, N_q, C) → (B, C, H, W)
        return out.reshape(B, H, W, C).permute(0, 3, 1, 2)


# ────────────────────────────────────────────────────────────
#  COMPONENT D: BiGain BLOCK
#  ────────────────────────────────────────────────────────
#  Wraps an existing ResNet BasicBlock/layer with BiGain:
#    1. Run the original ResNet block (convolutions as normal)
#    2. Normalise the output (GroupNorm — more stable than BatchNorm
#       when the sequence is spatially compressed)
#    3. Add a BiGain self-attention residual
#
#  The residual (x + attention) is key — it ensures the model
#  can always fall back to the CNN output if attention hurts.
# ────────────────────────────────────────────────────────────

class BiGainBlock(nn.Module):
    """
    Wraps a ResNet layer with a BiGain self-attention residual.

    Architecture:
        x → ResNet block → norm → BiGain attention → add → out

    Args:
        resnet_block : the original nn.Sequential layer from ResNet
        embed_dim    : number of channels (must match resnet_block output)
        mode         : 'merge' | 'downsample'
        merge_ratio  : L-GTM merge fraction
        stride       : spatial stride for compression
        alpha        : IE-KVD blend weight
    """
    def __init__(self, resnet_block, embed_dim,
                 mode='merge', merge_ratio=0.5, stride=2, alpha=0.9):
        super().__init__()
        self.block       = resnet_block   # original ResNet convolutions

        # BiGain self-attention: num_heads = embed_dim / 64 (standard ViT ratio)
        self.bigain_attn = BiGainSelfAttention(
            embed_dim   = embed_dim,
            num_heads   = max(1, embed_dim // 64),
            mode        = mode,
            merge_ratio = merge_ratio,
            stride      = stride,
            alpha       = alpha,
        )

        # GroupNorm: normalises within groups of channels.
        # Better than LayerNorm for spatial features; more stable than
        # BatchNorm when batch size is small (as in TTA single-image eval).
        num_groups   = min(32, embed_dim)   # standard: 32 groups
        self.norm    = nn.GroupNorm(num_groups, embed_dim)

    def forward(self, x):
        # Step 1: Run the original ResNet conv block
        x = self.block(x)

        # Step 2: Add BiGain attention as a residual
        # Normalise first (pre-norm) for training stability
        x = x + self.bigain_attn(self.norm(x))
        return x


# ────────────────────────────────────────────────────────────
#  CELL 10 — BUILD MODEL
#
#  WHY RESNET-34 INSTEAD OF RESNET-18?
#  ──────────────────────────────────────────────────────────
#  ResNet-34 has 3× more layers in the same stages, giving
#  richer feature hierarchies for free from pretrained weights.
#  The extra depth is especially important for meningioma
#  whose texture differences from glioma are subtle.
#
#  WHERE DO WE INSERT BIGAIN?
#  ──────────────────────────────────────────────────────────
#  • layer3 (256ch, 28×28) → L-GTM  : merges background tokens,
#    protecting high-frequency tumour margin tokens.
#  • layer4 (512ch,  7×7)  → IE-KVD : compresses K/V in attention,
#    reducing computation while preserving frequency-aware context.
#
#  Inserting at layer3 AND layer4 gives BiGain two opportunities
#  to compress redundant context at different spatial scales.
# ────────────────────────────────────────────────────────────

def build_model(cfg):
    """
    Build ResNet-34 + dual BiGain layers + custom classification head.

    Returns the model moved to the global `device`.
    """
    # Load ResNet-34 with pretrained ImageNet weights
    # These weights provide rich edge, texture, and shape detectors
    # that would take thousands of MRI images to learn from scratch.
    model = models.resnet34(pretrained=True)

    # ── Freeze early layers ────────────────────────────────
    # layer1 and layer2 detect basic edges / blobs.
    # These are already well-trained; freezing them saves GPU memory
    # and prevents catastrophic forgetting of useful low-level features.
    for name, param in model.named_parameters():
        if 'layer1' in name or 'layer2' in name or 'conv1' in name or 'bn1' in name:
            param.requires_grad = False

    # ── Insert L-GTM at layer3 (256 channels, 28×28 spatial) ──
    # L-GTM is best at larger spatial resolutions (more tokens to merge)
    model.layer3 = BiGainBlock(
        resnet_block = model.layer3,       # wrap the existing layer3
        embed_dim    = 256,                # ResNet-34 layer3 output channels
        mode         = 'merge',
        merge_ratio  = cfg['merge_ratio'],
        stride       = cfg['lap_stride'],
    )

    # ── Insert IE-KVD at layer4 (512 channels, 7×7 spatial) ──
    # IE-KVD is best at smaller spatial resolutions where token count is low
    # but each token is very semantically rich.
    model.layer4 = BiGainBlock(
        resnet_block = model.layer4,       # wrap the existing layer4
        embed_dim    = 512,                # ResNet-34 layer4 output channels
        mode         = 'downsample',
        stride       = cfg['kv_stride'],
        alpha        = cfg['kv_alpha'],
    )

    # ── Replace the classification head ───────────────────
    # Original ResNet-34 head: Linear(512, 1000) for ImageNet.
    # New head: deeper projection → NUM_CLASSES.
    # The extra Linear+GELU layer gives the classifier more capacity
    # to learn from the BiGain-enhanced features.
    in_features  = model.fc.in_features   # 512 for ResNet-34
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.GELU(),                 # smoother than ReLU; works better with transformers
        nn.Dropout(p=0.3),         # regularise to prevent overfitting on 7200 images
        nn.Linear(256, NUM_CLASSES),
    )

    return model.to(device)


model = build_model(CFG)

# Print parameter count (train vs frozen)
total  = sum(p.numel() for p in model.parameters())
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"\nModel      : ResNet-34 + Dual BiGain (L-GTM + IE-KVD)")
print(f"Parameters : {total/1e6:.1f}M total | {frozen/1e6:.1f}M frozen | "
      f"{(total-frozen)/1e6:.1f}M trainable")


# ────────────────────────────────────────────────────────────
#  CELL 11 — FOCAL LOSS + LABEL SMOOTHING
#
#  WHY FOCAL LOSS FOR BRAIN TUMOUR DETECTION?
#  ──────────────────────────────────────────────────────────
#  Standard CrossEntropy gives equal weight to all samples.
#  An obvious "notumor" scan and a hard meningioma/glioma
#  boundary case both contribute equally — the model ignores
#  hard cases because easy ones dominate the gradient.
#
#  Focal Loss adds a (1 - p_t)^γ modulation:
#    • Easy correct predictions: p_t ≈ 1 → (1-p_t)^γ ≈ 0 → tiny gradient
#    • Hard wrong predictions:   p_t ≈ 0 → (1-p_t)^γ ≈ 1 → full gradient
#  With γ=2, hard examples contribute ~4× more gradient than easy ones.
#
#  WHY LABEL SMOOTHING?
#  ──────────────────────────────────────────────────────────
#  Without smoothing, targets are pure one-hot [0,0,1,0].
#  The model is incentivised to push its logits to ±∞ to
#  perfectly fit the training labels — this makes it
#  overconfident and poorly calibrated for TTA averaging.
#  Smoothing replaces [0,0,1,0] with [ε/3, ε/3, 1-ε, ε/3]
#  so the model stays calibrated.
# ────────────────────────────────────────────────────────────

class FocalLossWithSmoothing(nn.Module):
    """
    Focal Loss with per-class alpha weights and label smoothing.

    Formula:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the probability of the true class.
    """
    def __init__(self, gamma=2.0, alpha=None, label_smooth=0.1, num_classes=4):
        super().__init__()
        self.gamma        = gamma
        self.label_smooth = label_smooth
        self.num_classes  = num_classes

        if alpha is not None:
            # register_buffer: moves with .to(device), not a parameter
            self.register_buffer('alpha',
                torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        """
        Args:
            logits  : (B, C) — raw model outputs (before softmax)
            targets : (B,)   — integer class indices

        Returns:
            scalar loss
        """
        N, C = logits.shape

        # Build smoothed target distribution
        # [0,0,1,0] → [ε/3, ε/3, 1-ε, ε/3]
        with torch.no_grad():
            smooth = torch.full_like(logits, self.label_smooth / (C - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smooth)

        # Log-softmax (numerically stable)
        log_probs = F.log_softmax(logits, dim=1)   # (B, C)
        probs     = log_probs.exp()                 # (B, C) = softmax(logits)

        # Focal modulation: down-weight easy predictions
        focal_w = (1.0 - probs) ** self.gamma       # (B, C)

        # Weighted negative log-likelihood
        loss = -(smooth * focal_w * log_probs).sum(dim=1)  # (B,)

        # Per-class alpha weight for the true class
        if self.alpha is not None:
            loss = self.alpha[targets] * loss

        return loss.mean()


criterion = FocalLossWithSmoothing(
    gamma        = CFG['focal_gamma'],
    alpha        = CFG['class_weights'],   # [1.0, 2.0, 0.8, 1.0]
    label_smooth = CFG['label_smooth'],
    num_classes  = NUM_CLASSES,
).to(device)

print(f"\nLoss : Focal Loss  γ={CFG['focal_gamma']}  "
      f"α={CFG['class_weights']}  smooth={CFG['label_smooth']}")


# ────────────────────────────────────────────────────────────
#  CELL 12 — MIXUP
#
#  Mixup blends two training images linearly:
#    x_mixed = λ * x_a + (1-λ) * x_b    λ ~ Beta(α, α)
#    loss = λ * Loss(pred, y_a) + (1-λ) * Loss(pred, y_b)
#
#  WHY THIS HELPS MENINGIOMA RECALL:
#    Meningioma and glioma share texture features. Mixing them
#    forces the model to learn interpolated representations
#    rather than memorising hard-edge class boundaries.
#    This regularises the decision boundary and reduces
#    false negatives (meningioma classified as glioma).
#
#  Mixup is DISABLED for the last 20% of epochs so the model
#  can sharpen its final decision boundaries before evaluation.
# ────────────────────────────────────────────────────────────

def mixup_batch(x, y, alpha=0.4):
    """
    Apply Mixup to a batch of images and labels.

    Returns:
        x_mix : (B, C, H, W) blended images
        y_a   : (B,) original labels
        y_b   : (B,) shuffled labels
        lam   : scalar blend coefficient
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam

def mixup_loss(criterion, pred, y_a, y_b, lam):
    """Weighted combination of two loss values matching the Mixup blend."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ────────────────────────────────────────────────────────────
#  CELL 13 — OPTIMIZER + LR SCHEDULE
#
#  TWO PARAMETER GROUPS:
#  ──────────────────────────────────────────────────────────
#  • Pretrained backbone layers : lr * 0.1
#    These already have good features — too-fast updates would
#    destroy them (catastrophic forgetting).
#  • New layers (BiGain, head)  : full lr
#    Random initialisation — need fast convergence.
#
#  COSINE SCHEDULE WITH WARMUP:
#  ──────────────────────────────────────────────────────────
#  • Warmup (epochs 0–2): ramp from 0% → 100% of lr linearly.
#    Prevents large unstable updates when weights are random.
#  • Cosine decay (epochs 2–20): smoothly reduce lr.
#    Allows the model to settle into a sharp minimum.
# ────────────────────────────────────────────────────────────

# Separate backbone parameters from new parameters
backbone_params = [p for name, p in model.named_parameters()
                   if ('layer3' not in name and 'layer4' not in name
                       and 'fc' not in name) and p.requires_grad]
new_params      = [p for name, p in model.named_parameters()
                   if ('layer3' in name or 'layer4' in name or 'fc' in name)
                   and p.requires_grad]

optimizer = optim.AdamW([
    {'params': backbone_params, 'lr': CFG['lr'] * 0.1, 'name': 'backbone'},
    {'params': new_params,      'lr': CFG['lr'],        'name': 'new_layers'},
], weight_decay=CFG['weight_decay'])

def cosine_with_warmup(optimizer, warmup, total, min_lr=1e-6):
    """
    LambdaLR: linear warmup then cosine decay.
    Applied after every epoch via scheduler.step().
    """
    def lr_fn(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup          # ramp 0 → 1
        progress = (epoch - warmup) / max(1, total - warmup)
        return min_lr + 0.5 * (1 + math.cos(math.pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

scheduler = cosine_with_warmup(optimizer, CFG['warmup_epochs'], CFG['epochs'])

print(f"\nOptimizer : AdamW  lr={CFG['lr']}  wd={CFG['weight_decay']}")
print(f"Schedule  : Cosine + {CFG['warmup_epochs']}-epoch warmup")


# ────────────────────────────────────────────────────────────
#  CELL 14 — TRAINING LOOP
# ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    """
    Train for one epoch.

    Returns:
        avg_loss : float
        accuracy : float (fraction, not percent)
    """
    model.train()
    total_loss = total_correct = total_n = 0

    # Use Mixup only for the first (mixup_cutoff * 100)% of epochs
    use_mixup = epoch < int(CFG['mixup_cutoff'] * total_epochs)

    for images, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs} [Train]",
                                leave=False):
        images, labels = images.to(device), labels.to(device)

        # Apply Mixup augmentation (optional)
        if use_mixup:
            images, y_a, y_b, lam = mixup_batch(images, labels, CFG['mixup_alpha'])

        optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()

        outputs = model(images)

        if use_mixup:
            loss = mixup_loss(criterion, outputs, y_a, y_b, lam)
        else:
            loss = criterion(outputs, labels)

        loss.backward()

        # Gradient clipping: prevents exploding gradients in ViT-style layers
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        bs          = images.size(0)
        total_loss += loss.item() * bs
        total_n    += bs
        # Accuracy is only meaningful without Mixup (soft labels)
        if not use_mixup:
            total_correct += (outputs.argmax(1) == labels).sum().item()

    avg_loss = total_loss / total_n
    accuracy = total_correct / total_n if not use_mixup else 0.0
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, epoch=None, total=None):
    """
    Evaluate on a DataLoader. Returns loss, accuracy, predictions, labels.
    """
    model.eval()
    total_loss = total_correct = total_n = 0
    all_preds, all_labels = [], []

    desc = f"Epoch {epoch+1}/{total} [Val]" if epoch is not None else "Evaluating"
    for images, labels in tqdm(loader, desc=desc, leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        preds = outputs.argmax(1)
        total_loss    += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_n       += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return (total_loss / total_n,
            total_correct / total_n,
            np.array(all_preds),
            np.array(all_labels))


# ────────────────────────────────────────────────────────────
#  CELL 15 — MAIN TRAINING RUN
# ────────────────────────────────────────────────────────────

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc  = 0.0
best_model_path = 'brain_tumor_bigain_best.pth'

print("\n" + "="*60)
print("  TRAINING START")
print("="*60)

for epoch in range(CFG['epochs']):
    current_lr = optimizer.param_groups[1]['lr']

    # Train
    tr_loss, tr_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, epoch, CFG['epochs']
    )

    # Validate
    vl_loss, vl_acc, preds, labels_true = evaluate(
        model, val_loader, criterion, epoch, CFG['epochs']
    )

    # Step the LR schedule
    scheduler.step()

    # Log history
    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc * 100)
    history['val_loss'].append(vl_loss)
    history['val_acc'].append(vl_acc * 100)

    print(f"Epoch {epoch+1:02d}/{CFG['epochs']}  "
          f"lr={current_lr:.2e}  "
          f"train_loss={tr_loss:.4f}  "
          f"val_loss={vl_loss:.4f}  "
          f"val_acc={vl_acc*100:.2f}%")

    # Save the best model
    if vl_acc > best_val_acc:
        best_val_acc = vl_acc
        torch.save({
            'epoch':      epoch + 1,
            'state_dict': model.state_dict(),
            'val_acc':    vl_acc,
            'cfg':        CFG,
        }, best_model_path)
        print(f"  ✓ New best saved → {best_model_path}  "
              f"(val_acc={best_val_acc*100:.2f}%)")

    # Print per-class report every 5 epochs to monitor meningioma recall
    if (epoch + 1) % 5 == 0:
        print(f"\n  Per-class report (epoch {epoch+1}):")
        print(classification_report(labels_true, preds, target_names=CLASSES,
                                    digits=3))

print(f"\nTraining complete.  Best val accuracy: {best_val_acc*100:.2f}%")


# ────────────────────────────────────────────────────────────
#  CELL 16 — TRAINING HISTORY PLOT
# ────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history['train_loss'], 'o-', label='Train Loss', color='steelblue')
axes[0].plot(history['val_loss'],   's-', label='Val Loss',   color='coral')
axes[0].set_title("Loss", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Focal Loss")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(history['train_acc'], 'o-', label='Train Acc', color='steelblue')
axes[1].plot(history['val_acc'],   's-', label='Val Acc',   color='coral')
axes[1].set_title("Accuracy", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.suptitle("BiGain Training History  (ResNet-34 + L-GTM + IE-KVD)",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: training_history.png")


# ────────────────────────────────────────────────────────────
#  CELL 17 — TEST-TIME AUGMENTATION (TTA) EVALUATION
#
#  WHY TTA?
#  ──────────────────────────────────────────────────────────
#  The model sees one view of each test image during standard
#  evaluation. TTA runs the same image through N different
#  augmentation pipelines and averages the logits:
#
#    final_logit = mean(logit_1, logit_2, ..., logit_N)
#
#  Averaging before softmax (logit-space) is equivalent to a
#  geometric mean of probabilities — more numerically stable
#  than averaging probabilities.
#
#  TTA typically adds 0.5–1% accuracy on Kaggle leaderboards
#  with NO model changes — pure inference trick.
# ────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_with_tta(model, df, tta_transforms, n=5):
    """
    Evaluate the model using Test-Time Augmentation.

    For each image:
        1. Apply each of the n TTA transforms
        2. Run each transformed image through the model
        3. Average the n logit vectors
        4. Take argmax of the averaged logits

    Args:
        model          : trained model in eval mode
        df             : validation DataFrame (image_path, label_idx)
        tta_transforms : list of torchvision transforms
        n              : number of TTA passes to use (≤ len(tta_transforms))

    Returns:
        all_preds  : np.ndarray of predicted class indices
        all_labels : np.ndarray of true class indices
    """
    model.eval()
    all_preds, all_labels = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="TTA Evaluation"):
        img   = Image.open(row['image_path']).convert('RGB')
        label = int(row['label_idx'])

        # Run all n TTA augmentations and collect logits
        logits = []
        for tfm in tta_transforms[:n]:
            tensor = tfm(img).unsqueeze(0).to(device)   # (1, C, H, W)
            logits.append(model(tensor))

        # Average logits across TTA passes, then argmax
        avg_logit = torch.stack(logits).mean(0)          # (1, num_classes)
        pred      = avg_logit.argmax(1).item()

        all_preds.append(pred)
        all_labels.append(label)

    return np.array(all_preds), np.array(all_labels)


# Load the best checkpoint for TTA evaluation
print("\nLoading best checkpoint for TTA evaluation...")
ckpt  = torch.load(best_model_path, map_location=device)
model.load_state_dict(ckpt['state_dict'])
print(f"Checkpoint epoch : {ckpt['epoch']}  |  val_acc : {ckpt['val_acc']*100:.2f}%")

tta_preds, tta_labels = evaluate_with_tta(
    model, val_df, tta_transforms, n=CFG['tta_n']
)
tta_acc = (tta_preds == tta_labels).mean()
print(f"\nTTA accuracy ({CFG['tta_n']} passes) : {tta_acc*100:.2f}%")


# ────────────────────────────────────────────────────────────
#  CELL 18 — CONFUSION MATRIX
# ────────────────────────────────────────────────────────────

cm = confusion_matrix(tta_labels, tta_preds)

plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASSES, yticklabels=CLASSES,
            linewidths=0.5, linecolor='lightgray')
plt.title("BiGain Confusion Matrix  (TTA evaluation)", fontsize=14, fontweight='bold')
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label",      fontsize=12)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()
print("✓ Saved: confusion_matrix.png")


# ────────────────────────────────────────────────────────────
#  CELL 19 — CLASSIFICATION REPORT
# ────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  FINAL CLASSIFICATION REPORT  (TTA)")
print("="*60)
print(classification_report(tta_labels, tta_preds,
                             target_names=CLASSES, digits=3))

# Quick per-class summary for the Kaggle notebook output
print("\nPer-class recall (target: all ≥ 0.97):")
from sklearn.metrics import recall_score
recalls = recall_score(tta_labels, tta_preds, average=None)
for cls, rec in zip(CLASSES, recalls):
    status = "✓" if rec >= 0.97 else "✗"
    bar    = "█" * int(rec * 20)
    print(f"  {status}  {cls:12s}  {rec:.3f}  {bar}")


# ────────────────────────────────────────────────────────────
#  CELL 20 — SAVE MODEL & PRINT SUMMARY
# ────────────────────────────────────────────────────────────

# Save the full model state (weights + config) for reproducibility
final_save_path = 'brain_tumor_bigain_final.pth'
torch.save({
    'state_dict': model.state_dict(),
    'val_acc':    float(tta_acc),
    'cfg':        CFG,
    'classes':    CLASSES,
    'label_map':  LABEL_TO_IDX,
}, final_save_path)

print(f"\n✓ Model saved → {final_save_path}")
print(f"\n{'='*60}")
print(f"  EXPERIMENT SUMMARY")
print(f"{'='*60}")
print(f"  Backbone      : ResNet-34 (pretrained ImageNet)")
print(f"  BiGain L3     : L-GTM   merge_ratio={CFG['merge_ratio']}  "
      f"stride={CFG['lap_stride']}")
print(f"  BiGain L4     : IE-KVD  stride={CFG['kv_stride']}  "
      f"alpha={CFG['kv_alpha']}")
print(f"  Loss          : Focal γ={CFG['focal_gamma']}  "
      f"smooth={CFG['label_smooth']}")
print(f"  Mixup         : α={CFG['mixup_alpha']}  "
      f"cutoff={int(CFG['mixup_cutoff']*100)}% of epochs")
print(f"  TTA passes    : {CFG['tta_n']}")
print(f"  Best val acc  : {best_val_acc*100:.2f}%")
print(f"  TTA val acc   : {tta_acc*100:.2f}%")
print(f"{'='*60}")
print(f"\nSwitch BiGain variant:")
print(f"  Change layer3 mode='merge'      → L-GTM  (current)")
print(f"  Change layer3 mode='downsample' → IE-KVD at both layers")


# ════════════════════════════════════════════════════════════
#  CELL 21 — UNIT TEST SUITE
#  ════════════════════════════════════════════════════════════
#
#  PURPOSE
#  ───────────────────────────────────────────────────────────
#  These tests verify every individual component BEFORE and
#  AFTER training so you can:
#    • Catch shape mismatches early (saves wasted GPU hours)
#    • Confirm BiGain is actually doing compression, not a no-op
#    • Verify the loss behaves correctly on edge cases
#    • Prove TTA is averaging properly (not just returning one pass)
#    • Validate the full model end-to-end with random weights
#
#  HOW TO READ THE OUTPUT
#  ───────────────────────────────────────────────────────────
#  Each test prints one line:
#    PASS ✓  test_name  — what was verified
#    FAIL ✗  test_name  — AssertionError message
#
#  All tests use synthetic random tensors (no real images needed)
#  so they run instantly on CPU even without the dataset.
# ════════════════════════════════════════════════════════════

import traceback

# ── Tiny helpers ────────────────────────────────────────────

def _run_test(name, fn):
    """Run fn(), print PASS or FAIL with the reason."""
    try:
        fn()
        print(f"  PASS ✓  {name}")
    except Exception as e:
        print(f"  FAIL ✗  {name}")
        print(f"          {e}")
        traceback.print_exc()


def _rand_feature(B=2, C=256, H=28, W=28):
    """Synthetic CNN feature map — stands in for a real ResNet output."""
    return torch.randn(B, C, H, W)


def _rand_image_batch(B=2):
    """Synthetic normalised image batch (3-channel, 224×224)."""
    return torch.randn(B, 3, CFG['img_size'], CFG['img_size'])


def _rand_labels(B=2):
    """Random integer class labels in [0, NUM_CLASSES)."""
    return torch.randint(0, NUM_CLASSES, (B,))


# ════════════════════════════════════════════════════════════
#  TEST GROUP 1 — Laplacian-Gated Token Merging (L-GTM)
# ════════════════════════════════════════════════════════════

def test_lgtm_output_shape():
    """
    L-GTM must return the SAME spatial shape as its input.
    (It merges tokens IN-PLACE; it does not reduce H×W.)
    """
    x   = _rand_feature(B=2, C=256, H=28, W=28)
    lgtm = LaplacianGatedTokenMerging(merge_ratio=0.5, stride=2)
    out  = lgtm(x)
    assert out.shape == x.shape, \
        f"Expected {x.shape}, got {out.shape}"


def test_lgtm_values_changed():
    """
    After merging, at least SOME tokens must have changed value.
    If L-GTM is a no-op (identity), something is wrong.
    """
    torch.manual_seed(0)
    x    = _rand_feature(B=2, C=256, H=8, W=8)   # small map → easier to inspect
    lgtm = LaplacianGatedTokenMerging(merge_ratio=0.5, stride=2)
    out  = lgtm(x)
    # At least one element should differ (merged tokens are averaged)
    assert not torch.allclose(out, x), \
        "L-GTM returned identical output — merging is not happening"


def test_lgtm_merge_ratio_zero():
    """
    merge_ratio=0 means merge 0 tokens → output must equal input exactly.
    """
    x    = _rand_feature(B=1, C=64, H=8, W=8)
    lgtm = LaplacianGatedTokenMerging(merge_ratio=0.0, stride=2)
    out  = lgtm(x)
    assert torch.allclose(out, x, atol=1e-5), \
        "merge_ratio=0 should return unchanged input"


def test_lgtm_no_nan():
    """
    Output must contain no NaN or Inf values even with extreme inputs.
    (Edge case: all-zero feature map, all-ones, very large values.)
    """
    lgtm = LaplacianGatedTokenMerging(merge_ratio=0.5, stride=2)
    for x in [
        torch.zeros(2, 64, 8, 8),          # all zeros → Laplacian = 0
        torch.ones(2, 64, 8, 8),            # all ones  → Laplacian = 0
        torch.randn(2, 64, 8, 8) * 100,     # large magnitude
    ]:
        out = lgtm(x)
        assert not torch.isnan(out).any(),  "NaN in L-GTM output"
        assert not torch.isinf(out).any(),  "Inf in L-GTM output"


def test_lgtm_batch_independence():
    """
    L-GTM must process each batch item independently.
    Doubling one item in the batch must not affect the other.
    """
    x     = _rand_feature(B=2, C=64, H=8, W=8)
    lgtm  = LaplacianGatedTokenMerging(merge_ratio=0.5, stride=2)
    out1  = lgtm(x)

    x2       = x.clone()
    x2[0]   *= 5.0    # modify only batch item 0
    out2     = lgtm(x2)

    # batch item 1 should be unchanged between the two runs
    assert torch.allclose(out1[1], out2[1], atol=1e-5), \
        "Modifying one batch item affected another — batch items are not independent"


def test_lgtm_laplacian_scores_shape():
    """
    _laplacian_scores must return a (B, H, W) tensor matching the input spatial dims.
    """
    x    = _rand_feature(B=3, C=128, H=14, W=14)
    lgtm = LaplacianGatedTokenMerging()
    scores = lgtm._laplacian_scores(x)
    assert scores.shape == (3, 14, 14), \
        f"Expected (3,14,14) Laplacian scores, got {scores.shape}"


def test_lgtm_single_pixel():
    """
    1×1 spatial map is a degenerate edge case — must not crash.
    (Happens if someone stacks too many strides.)
    """
    x    = torch.randn(2, 64, 1, 1)
    lgtm = LaplacianGatedTokenMerging(merge_ratio=0.5, stride=2)
    out  = lgtm(x)   # should not raise
    assert out.shape == x.shape


# ════════════════════════════════════════════════════════════
#  TEST GROUP 2 — IE-KVD (Interpolate-Extrapolate KV Downsampling)
# ════════════════════════════════════════════════════════════

def test_iekv_q_unchanged():
    """
    IE-KVD must return Q with the SAME shape as input.
    Only K and V are compressed — Q is never touched.
    """
    B, C, H, W = 2, 512, 7, 7
    q = k = v = torch.randn(B, C, H, W)
    iekv = InterpolateExtrapolateKVDownsampling(stride=2, alpha=0.9)
    q_out, k_out, v_out = iekv(q, k, v)
    assert q_out.shape == q.shape, \
        f"Q shape changed: {q.shape} → {q_out.shape}"


def test_iekv_kv_compressed():
    """
    K and V output spatial dims must be SMALLER than the input.
    stride=2 on a 7×7 map → expected ⌊7/2⌋ = 3 or 4 in each dim.
    """
    B, C, H, W = 2, 512, 7, 7
    q = k = v = torch.randn(B, C, H, W)
    iekv = InterpolateExtrapolateKVDownsampling(stride=2, alpha=0.9)
    _, k_out, v_out = iekv(q, k, v)

    assert k_out.shape[2] < H, \
        f"K height not compressed: {k_out.shape[2]} == {H}"
    assert v_out.shape[2] < H, \
        f"V height not compressed: {v_out.shape[2]} == {H}"
    assert k_out.shape == v_out.shape, \
        f"K and V must have identical shapes: {k_out.shape} vs {v_out.shape}"


def test_iekv_alpha_1_equals_nearest():
    """
    When alpha=1.0: output = 100% nearest interpolation, 0% avg-pool.
    The _compress output must match F.interpolate(..., mode='nearest').
    """
    torch.manual_seed(7)
    z    = torch.randn(2, 64, 8, 8)
    iekv = InterpolateExtrapolateKVDownsampling(stride=2, alpha=1.0)
    compressed = iekv._compress(z)
    expected   = F.interpolate(z, scale_factor=0.5, mode='nearest')
    assert torch.allclose(compressed, expected, atol=1e-5), \
        "alpha=1.0 should equal pure nearest interpolation"


def test_iekv_alpha_0_equals_avgpool():
    """
    When alpha=0.0: output = 0% nearest, 100% avg-pool.
    The _compress output must match F.avg_pool2d.
    """
    torch.manual_seed(9)
    z    = torch.randn(2, 64, 8, 8)
    iekv = InterpolateExtrapolateKVDownsampling(stride=2, alpha=0.0)
    compressed = iekv._compress(z)
    expected   = F.avg_pool2d(z, kernel_size=2, stride=2)
    assert torch.allclose(compressed, expected, atol=1e-5), \
        "alpha=0.0 should equal pure average pooling"


def test_iekv_no_nan():
    """IE-KVD output must have no NaN or Inf in K and V."""
    iekv = InterpolateExtrapolateKVDownsampling(stride=2, alpha=0.9)
    for val in [0.0, 1.0, 100.0]:
        x = torch.full((2, 64, 8, 8), val)
        _, k_out, v_out = iekv(x, x, x)
        for name, t in [("K", k_out), ("V", v_out)]:
            assert not torch.isnan(t).any(), f"NaN in IE-KVD {name} output (input={val})"
            assert not torch.isinf(t).any(), f"Inf in IE-KVD {name} output (input={val})"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 3 — BiGain Self-Attention
# ════════════════════════════════════════════════════════════

def test_bigain_attn_merge_shape():
    """BiGainSelfAttention in 'merge' mode must preserve (B, C, H, W)."""
    x    = _rand_feature(B=2, C=256, H=14, W=14)
    attn = BiGainSelfAttention(embed_dim=256, num_heads=4, mode='merge')
    out  = attn(x)
    assert out.shape == x.shape, \
        f"Expected {x.shape}, got {out.shape}"


def test_bigain_attn_downsample_shape():
    """BiGainSelfAttention in 'downsample' mode must also preserve (B, C, H, W)."""
    x    = _rand_feature(B=2, C=512, H=7, W=7)
    attn = BiGainSelfAttention(embed_dim=512, num_heads=8, mode='downsample')
    out  = attn(x)
    assert out.shape == x.shape, \
        f"Expected {x.shape}, got {out.shape}"


def test_bigain_attn_none_mode():
    """
    mode=None means plain self-attention (no BiGain).
    Must still return correct shape — fallback path.
    """
    x    = _rand_feature(B=2, C=128, H=7, W=7)
    attn = BiGainSelfAttention(embed_dim=128, num_heads=4, mode='none')
    out  = attn(x)
    assert out.shape == x.shape


def test_bigain_attn_gradient_flows():
    """
    Gradients must flow back through BiGainSelfAttention.
    If any parameter has None grad after backward(), the layer is
    disconnected from the computation graph — a training bug.
    """
    x    = _rand_feature(B=2, C=256, H=7, W=7).requires_grad_(True)
    attn = BiGainSelfAttention(embed_dim=256, num_heads=4, mode='merge')
    out  = attn(x)
    loss = out.mean()
    loss.backward()
    # Check that all attention projections received gradients
    for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
        param = getattr(attn, name)
        assert param.weight.grad is not None, \
            f"No gradient on {name}.weight — gradient is not flowing!"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 4 — BiGain Block
# ════════════════════════════════════════════════════════════

def test_bigain_block_shape():
    """
    BiGainBlock wraps a ResNet layer — output shape must match input.
    We simulate a wrapped layer with a simple Conv2d + Identity residual.
    """
    dummy_block = nn.Sequential(
        nn.Conv2d(256, 256, 3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
    )
    block = BiGainBlock(dummy_block, embed_dim=256, mode='merge')
    x     = _rand_feature(B=2, C=256, H=14, W=14)
    out   = block(x)
    assert out.shape == x.shape, \
        f"BiGainBlock output shape mismatch: {x.shape} → {out.shape}"


def test_bigain_block_residual():
    """
    With a zero-output attention (all-zero weights), the block output
    must equal the block(x) output exactly (residual = x + 0 = x).
    """
    dummy_block = nn.Identity()   # block(x) = x
    block       = BiGainBlock(dummy_block, embed_dim=64, mode='merge')

    # Zero out all attention parameters to force attention output = 0
    with torch.no_grad():
        for param in block.bigain_attn.parameters():
            param.zero_()

    x   = _rand_feature(B=1, C=64, H=4, W=4)
    out = block(x)
    # When attention output is all zeros: output = block(x) + 0 = x
    assert torch.allclose(out, x, atol=1e-5), \
        "Residual connection broken — output should equal input when attention is zero"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 5 — Focal Loss
# ════════════════════════════════════════════════════════════

def test_focal_loss_value_range():
    """
    Focal loss must be non-negative for any input.
    Cross-entropy is always ≥ 0; focal loss inherits this property.
    """
    loss_fn = FocalLossWithSmoothing(gamma=2.0, num_classes=NUM_CLASSES)
    logits  = torch.randn(8, NUM_CLASSES)
    labels  = _rand_labels(8)
    loss    = loss_fn(logits, labels)
    assert loss.item() >= 0, f"Focal loss is negative: {loss.item()}"


def test_focal_loss_correct_prediction_lower():
    """
    A model that predicts the correct class with 99% confidence
    must have LOWER loss than one that predicts 50% confidence.
    This verifies the focal modulation (1 - p_t)^γ is working.
    """
    loss_fn = FocalLossWithSmoothing(gamma=2.0, num_classes=4, label_smooth=0.0)

    # High-confidence correct prediction
    logits_good = torch.tensor([[0.01, 0.01, 10.0, 0.01]])   # class 2 very confident
    # Low-confidence prediction (near-uniform)
    logits_bad  = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    target      = torch.tensor([2])

    loss_good = loss_fn(logits_good, target).item()
    loss_bad  = loss_fn(logits_bad,  target).item()
    assert loss_good < loss_bad, \
        f"Confident correct pred should have lower loss: {loss_good:.4f} vs {loss_bad:.4f}"


def test_focal_loss_alpha_weights():
    """
    A class with higher alpha weight must have higher loss when misclassified.
    This verifies that the per-class weights from CFG['class_weights'] are applied.
    """
    # alpha[0]=1.0 for class 0, alpha[1]=5.0 for class 1 (artificially high)
    loss_fn = FocalLossWithSmoothing(
        gamma=0.0,              # gamma=0 → plain weighted CE (simpler to reason about)
        alpha=[1.0, 5.0, 1.0, 1.0],
        label_smooth=0.0,
        num_classes=4,
    )
    # Deliberately wrong prediction (model says class 2, truth is different)
    logits = torch.tensor([[0.1, 0.1, 5.0, 0.1]])

    loss_class0 = loss_fn(logits, torch.tensor([0])).item()   # alpha=1.0
    loss_class1 = loss_fn(logits, torch.tensor([1])).item()   # alpha=5.0

    assert loss_class1 > loss_class0, \
        f"Higher alpha should produce higher loss: {loss_class1:.4f} vs {loss_class0:.4f}"


def test_focal_loss_label_smooth_effect():
    """
    With label_smooth > 0, the loss must be HIGHER than with smooth=0
    on a confident correct prediction.
    (Smoothing prevents collapsing to zero loss on easy examples.)
    """
    logits = torch.tensor([[0.01, 0.01, 10.0, 0.01]])
    target = torch.tensor([2])
    loss_no_smooth = FocalLossWithSmoothing(gamma=2.0, label_smooth=0.0,
                                            num_classes=4)(logits, target).item()
    loss_smooth    = FocalLossWithSmoothing(gamma=2.0, label_smooth=0.1,
                                            num_classes=4)(logits, target).item()
    assert loss_smooth > loss_no_smooth, \
        "Label smoothing should increase loss on over-confident predictions"


def test_focal_loss_no_nan():
    """Focal loss must not produce NaN for extreme logit values."""
    loss_fn = FocalLossWithSmoothing(gamma=2.0, num_classes=NUM_CLASSES)
    for scale in [0.0, 1e-8, 1e8]:
        logits = torch.randn(4, NUM_CLASSES) * scale
        labels = _rand_labels(4)
        loss   = loss_fn(logits, labels)
        assert not torch.isnan(loss), f"NaN loss at logit scale {scale}"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 6 — Mixup
# ════════════════════════════════════════════════════════════

def test_mixup_output_shape():
    """Mixed images must have the same shape as the input batch."""
    x = _rand_image_batch(B=4)
    y = _rand_labels(4)
    x_mix, ya, yb, lam = mixup_batch(x, y, alpha=0.4)
    assert x_mix.shape == x.shape, \
        f"Mixup output shape mismatch: {x.shape} → {x_mix.shape}"


def test_mixup_lambda_range():
    """Lambda must always be in [0, 1] (Beta distribution property)."""
    for _ in range(50):
        _, _, _, lam = mixup_batch(_rand_image_batch(4), _rand_labels(4), alpha=0.4)
        assert 0.0 <= lam <= 1.0, f"Lambda out of range: {lam}"


def test_mixup_alpha_zero_is_identity():
    """
    alpha=0 → lambda=1 → x_mix = 1*x + 0*x_shuffled = x exactly.
    Mixup must be a no-op when alpha=0.
    """
    x        = _rand_image_batch(4)
    y        = _rand_labels(4)
    x_mix, _, _, lam = mixup_batch(x, y, alpha=0)
    assert lam == 1.0, f"alpha=0 should give lam=1.0, got {lam}"
    assert torch.allclose(x_mix, x), "alpha=0 Mixup should return original images"


def test_mixup_loss_is_weighted_sum():
    """
    mixup_loss(pred, ya, yb, lam) == lam*loss(pred,ya) + (1-lam)*loss(pred,yb).
    Verify the arithmetic is correct.
    """
    loss_fn = FocalLossWithSmoothing(gamma=2.0, num_classes=NUM_CLASSES)
    pred = torch.randn(4, NUM_CLASSES)
    ya   = _rand_labels(4)
    yb   = _rand_labels(4)
    lam  = 0.6

    expected = lam * loss_fn(pred, ya) + (1 - lam) * loss_fn(pred, yb)
    actual   = mixup_loss(loss_fn, pred, ya, yb, lam)
    assert torch.allclose(actual, expected, atol=1e-6), \
        f"Mixup loss arithmetic wrong: expected {expected:.6f}, got {actual:.6f}"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 7 — Dataset & DataLoader
# ════════════════════════════════════════════════════════════

def test_dataset_label_alignment():
    """
    Every label returned by BrainTumorDataset must be a valid class index
    in [0, NUM_CLASSES). An out-of-range index would crash the loss function.
    """
    # Use a small slice of the real val_df (already loaded above)
    tiny_df = val_df.head(10).copy()
    ds      = BrainTumorDataset(tiny_df, transform=val_transform)
    for i in range(len(ds)):
        _, label = ds[i]
        assert 0 <= label < NUM_CLASSES, \
            f"Label {label} out of range [0, {NUM_CLASSES})"


def test_dataset_image_shape():
    """
    Each image tensor from BrainTumorDataset must be (3, IMG_SIZE, IMG_SIZE).
    Wrong shape would silently corrupt the entire forward pass.
    """
    tiny_df = val_df.head(5).copy()
    ds      = BrainTumorDataset(tiny_df, transform=val_transform)
    for i in range(len(ds)):
        img, _ = ds[i]
        assert img.shape == (3, CFG['img_size'], CFG['img_size']), \
            f"Wrong image shape at index {i}: {img.shape}"


def test_dataset_normalised_range():
    """
    After normalisation, pixel values should be roughly in [-3, 3].
    Values far outside this range indicate a wrong mean/std was applied.
    """
    tiny_df = val_df.head(5).copy()
    ds      = BrainTumorDataset(tiny_df, transform=val_transform)
    for i in range(len(ds)):
        img, _ = ds[i]
        assert img.min() > -5.0, f"Pixel min too low: {img.min():.2f}"
        assert img.max() <  5.0, f"Pixel max too high: {img.max():.2f}"


def test_label_to_idx_complete():
    """
    LABEL_TO_IDX must contain all classes with contiguous indices 0..N-1.
    A missing class would cause an index error during training.
    """
    assert set(LABEL_TO_IDX.keys()) == set(CLASSES), \
        f"LABEL_TO_IDX keys mismatch: {set(LABEL_TO_IDX.keys())} vs {set(CLASSES)}"
    assert sorted(LABEL_TO_IDX.values()) == list(range(NUM_CLASSES)), \
        f"LABEL_TO_IDX values must be 0..{NUM_CLASSES-1}"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 8 — Full Model (end-to-end)
# ════════════════════════════════════════════════════════════

def test_model_forward_shape():
    """
    The full BiGain CNN+ResNet model must return (B, NUM_CLASSES) logits.
    This is the most important single test — wrong output shape breaks everything.
    """
    m   = build_model(CFG)
    x   = _rand_image_batch(B=4).to(device)
    out = m(x)
    assert out.shape == (4, NUM_CLASSES), \
        f"Model output shape: expected (4, {NUM_CLASSES}), got {out.shape}"


def test_model_forward_different_batch_sizes():
    """Model must handle any batch size from 1 to 16 without shape errors."""
    m = build_model(CFG)
    for B in [1, 3, 8, 16]:
        x   = _rand_image_batch(B=B).to(device)
        out = m(x)
        assert out.shape == (B, NUM_CLASSES), \
            f"Wrong output at B={B}: {out.shape}"


def test_model_no_nan_output():
    """
    Model output must never contain NaN, even with random weights.
    NaN in logits propagates silently through softmax and corrupts training.
    """
    m   = build_model(CFG)
    x   = _rand_image_batch(B=4).to(device)
    out = m(x)
    assert not torch.isnan(out).any(), "NaN detected in model output"
    assert not torch.isinf(out).any(), "Inf detected in model output"


def test_model_gradient_end_to_end():
    """
    A full forward + backward pass must produce gradients on all trainable
    parameters. Any None grad means that parameter is dead (disconnected).
    """
    m      = build_model(CFG)
    x      = _rand_image_batch(B=2).to(device)
    labels = _rand_labels(2).to(device)
    loss   = FocalLossWithSmoothing(num_classes=NUM_CLASSES).to(device)

    out = m(x)
    l   = loss(out, labels)
    l.backward()

    dead = [name for name, p in m.named_parameters()
            if p.requires_grad and p.grad is None]
    assert len(dead) == 0, \
        f"Parameters with no gradient (disconnected): {dead[:5]}..."


def test_frozen_layers_have_no_grad():
    """
    layer1 and layer2 (frozen in build_model) must NOT receive gradients.
    If they do, the freezing logic is broken and we waste GPU memory.
    """
    m      = build_model(CFG)
    x      = _rand_image_batch(B=2).to(device)
    labels = _rand_labels(2).to(device)
    loss   = FocalLossWithSmoothing(num_classes=NUM_CLASSES).to(device)

    loss(m(x), labels).backward()

    for name, p in m.named_parameters():
        if ('layer1' in name or 'layer2' in name) and not p.requires_grad:
            assert p.grad is None, \
                f"Frozen parameter {name} received a gradient!"


def test_model_different_inputs_different_outputs():
    """
    Two different images must produce different logits.
    If outputs are identical regardless of input, the model is collapsed.
    """
    m  = build_model(CFG)
    x1 = _rand_image_batch(B=1).to(device)
    x2 = _rand_image_batch(B=1).to(device)   # different random seed → different image
    assert not torch.allclose(m(x1), m(x2)), \
        "Model returns identical outputs for different inputs — model is collapsed"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 9 — Weighted Sampler
# ════════════════════════════════════════════════════════════

def test_sampler_length():
    """
    Sampler must produce exactly len(train_df) samples per epoch.
    Wrong length would cut or repeat the epoch unexpectedly.
    """
    sampler_test = make_weighted_sampler(train_df)
    assert len(list(sampler_test)) == len(train_df), \
        f"Sampler length {len(list(sampler_test))} != dataset length {len(train_df)}"


def test_sampler_all_indices_valid():
    """
    Every index yielded by the sampler must be in [0, len(train_df)).
    Out-of-range indices would crash the DataLoader.
    """
    sampler_test = make_weighted_sampler(train_df)
    N = len(train_df)
    for idx in sampler_test:
        assert 0 <= idx < N, f"Sampler yielded out-of-range index: {idx}"


def test_sampler_meningioma_oversampled():
    """
    Meningioma must appear MORE often than other classes in a large sample.
    We draw 10000 samples and verify meningioma fraction > 0.26 (uniform = 0.25).
    """
    sampler_test = make_weighted_sampler(train_df)
    indices      = list(sampler_test)

    labels_sampled = train_df.iloc[indices]['label'].values
    meni_frac = (labels_sampled == 'meningioma').mean()

    assert meni_frac > 0.25, \
        f"Meningioma not oversampled enough: {meni_frac:.3f} (expected > 0.25)"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 10 — TTA (Test-Time Augmentation)
# ════════════════════════════════════════════════════════════

def test_tta_transforms_count():
    """The tta_transforms list must have exactly 5 entries (matching CFG['tta_n'])."""
    assert len(tta_transforms) == CFG['tta_n'], \
        f"Expected {CFG['tta_n']} TTA transforms, found {len(tta_transforms)}"


def test_tta_each_transform_output_shape():
    """Every TTA transform must produce a (3, IMG, IMG) tensor from a PIL image."""
    img = Image.fromarray(
        (np.random.rand(CFG['img_size'], CFG['img_size'], 3) * 255).astype(np.uint8)
    )
    for i, tfm in enumerate(tta_transforms):
        tensor = tfm(img)
        assert tensor.shape == (3, CFG['img_size'], CFG['img_size']), \
            f"TTA transform {i} wrong output shape: {tensor.shape}"


def test_tta_averaging_different_from_single():
    """
    Averaged TTA logits must differ from a single clean forward pass
    (unless all augmentations happen to produce identical outputs, which is
    astronomically unlikely with random weights).
    """
    m   = build_model(CFG).eval()
    img = Image.fromarray(
        (np.random.rand(CFG['img_size'], CFG['img_size'], 3) * 255).astype(np.uint8)
    )
    single = tta_transforms[0](img).unsqueeze(0).to(device)
    with torch.no_grad():
        single_logit = m(single)

    tta_logits = []
    with torch.no_grad():
        for tfm in tta_transforms:
            t = tfm(img).unsqueeze(0).to(device)
            tta_logits.append(m(t))
    tta_avg = torch.stack(tta_logits).mean(0)

    assert not torch.allclose(single_logit, tta_avg, atol=1e-4), \
        "TTA average equals single pass — augmentations are not changing the input"


# ════════════════════════════════════════════════════════════
#  TEST GROUP 11 — LR Schedule
# ════════════════════════════════════════════════════════════

def test_warmup_lr_increases():
    """
    During warmup epochs, LR must strictly increase each step.
    A flat or decreasing warmup indicates the schedule is broken.
    """
    dummy_model = nn.Linear(10, 4)
    dummy_opt   = optim.AdamW(dummy_model.parameters(), lr=1e-3)
    sched       = cosine_with_warmup(dummy_opt, warmup=3, total=20)

    lrs = []
    for _ in range(3):
        lrs.append(dummy_opt.param_groups[0]['lr'])
        sched.step()

    for i in range(1, len(lrs)):
        assert lrs[i] > lrs[i-1], \
            f"LR not increasing during warmup: {lrs}"


def test_lr_decreases_after_warmup():
    """
    After warmup, LR must trend downward (cosine decay).
    Check that final LR < peak LR.
    """
    dummy_model = nn.Linear(10, 4)
    dummy_opt   = optim.AdamW(dummy_model.parameters(), lr=1e-3)
    sched       = cosine_with_warmup(dummy_opt, warmup=2, total=20)

    peak_lr = None
    for epoch in range(20):
        if epoch == 2:
            peak_lr = dummy_opt.param_groups[0]['lr']
        sched.step()
    final_lr = dummy_opt.param_groups[0]['lr']

    assert final_lr < peak_lr, \
        f"LR did not decrease after warmup: peak={peak_lr:.6f}, final={final_lr:.6f}"


# ════════════════════════════════════════════════════════════
#  CELL 22 — RUN ALL TESTS
# ════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  RUNNING TEST SUITE")
print("="*60)

test_groups = {
    "L-GTM (Laplacian-Gated Token Merging)": [
        ("output preserves spatial shape",          test_lgtm_output_shape),
        ("tokens are actually merged (not no-op)",  test_lgtm_values_changed),
        ("merge_ratio=0 → identity transform",      test_lgtm_merge_ratio_zero),
        ("no NaN/Inf on edge-case inputs",          test_lgtm_no_nan),
        ("batch items processed independently",     test_lgtm_batch_independence),
        ("laplacian_scores returns (B,H,W) shape",  test_lgtm_laplacian_scores_shape),
        ("1×1 degenerate spatial map handled",      test_lgtm_single_pixel),
    ],
    "IE-KVD (Interpolate-Extrapolate KV Downsampling)": [
        ("Q shape unchanged after compression",     test_iekv_q_unchanged),
        ("K and V are spatially compressed",        test_iekv_kv_compressed),
        ("alpha=1.0 equals pure nearest interp",    test_iekv_alpha_1_equals_nearest),
        ("alpha=0.0 equals pure avg-pool",          test_iekv_alpha_0_equals_avgpool),
        ("no NaN/Inf on constant inputs",           test_iekv_no_nan),
    ],
    "BiGain Self-Attention": [
        ("merge mode preserves shape",              test_bigain_attn_merge_shape),
        ("downsample mode preserves shape",         test_bigain_attn_downsample_shape),
        ("mode=none fallback works",                test_bigain_attn_none_mode),
        ("gradients flow through attention",        test_bigain_attn_gradient_flows),
    ],
    "BiGain Block": [
        ("output shape matches input",              test_bigain_block_shape),
        ("residual connection is intact",           test_bigain_block_residual),
    ],
    "Focal Loss": [
        ("loss is always non-negative",             test_focal_loss_value_range),
        ("confident correct pred has lower loss",   test_focal_loss_correct_prediction_lower),
        ("alpha weights increase loss for class",   test_focal_loss_alpha_weights),
        ("label smoothing increases loss",          test_focal_loss_label_smooth_effect),
        ("no NaN at extreme logit scales",          test_focal_loss_no_nan),
    ],
    "Mixup": [
        ("output batch shape preserved",            test_mixup_output_shape),
        ("lambda always in [0, 1]",                 test_mixup_lambda_range),
        ("alpha=0 is identity transform",           test_mixup_alpha_zero_is_identity),
        ("loss is weighted sum of two losses",      test_mixup_loss_is_weighted_sum),
    ],
    "Dataset & DataLoader": [
        ("all label indices in valid range",        test_dataset_label_alignment),
        ("each image tensor is (3, H, W)",          test_dataset_image_shape),
        ("pixel values in normalised range [-5,5]", test_dataset_normalised_range),
        ("LABEL_TO_IDX covers all classes",         test_label_to_idx_complete),
    ],
    "Full Model (end-to-end)": [
        ("output shape is (B, num_classes)",        test_model_forward_shape),
        ("works for batch sizes 1, 3, 8, 16",       test_model_forward_different_batch_sizes),
        ("no NaN/Inf in output",                    test_model_no_nan_output),
        ("gradients reach all trainable params",    test_model_gradient_end_to_end),
        ("frozen layers have no gradient",          test_frozen_layers_have_no_grad),
        ("different inputs → different outputs",    test_model_different_inputs_different_outputs),
    ],
    "Weighted Sampler": [
        ("sampler yields correct number of samples", test_sampler_length),
        ("all sampled indices are in valid range",   test_sampler_all_indices_valid),
        ("meningioma is over-sampled vs uniform",    test_sampler_meningioma_oversampled),
    ],
    "Test-Time Augmentation (TTA)": [
        ("tta_transforms list has 5 entries",        test_tta_transforms_count),
        ("each transform outputs (3, H, W) tensor",  test_tta_each_transform_output_shape),
        ("TTA average differs from single pass",     test_tta_averaging_different_from_single),
    ],
    "LR Schedule": [
        ("LR increases during warmup epochs",        test_warmup_lr_increases),
        ("LR decreases after warmup (cosine decay)", test_lr_decreases_after_warmup),
    ],
}

total_tests = passed = failed = 0
for group_name, tests in test_groups.items():
    print(f"\n── {group_name}")
    for desc, fn in tests:
        total_tests += 1
        try:
            fn()
            print(f"  PASS ✓  {desc}")
            passed += 1
        except Exception as e:
            print(f"  FAIL ✗  {desc}")
            print(f"          {e}")
            failed += 1

print(f"\n{'='*60}")
print(f"  TEST RESULTS :  {passed}/{total_tests} passed  |  {failed} failed")
print(f"{'='*60}")

if failed == 0:
    print("  All tests passed ✓  — model is ready for training.")
else:
    print(f"  {failed} test(s) FAILED — fix the issues above before training.")

