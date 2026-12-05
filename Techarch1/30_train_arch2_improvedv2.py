"""
Technical Architecture 2 (improved): DCON dual-view augmentation + DAFC feature calibration
==========================================================================================

Runs on the same data setup as Technical Architecture 1:
    outputs/01_metadata/dual_view_splits.csv
    (columns: image_id, domain, label, split, original_view, lung_view, views_valid)

Protocol (identical to the Arch 1 domain-generalization scripts):
    Train       : source domain(s), split == "train"
    Checkpoint  : source domain(s), split == "validation"   (class-balanced BCE only)
    Final test  : target domain(s), split == "test"  (or every target image with --target-split all)
    The target domain is never used for training, early stopping or threshold choice.

What is new compared with the first Architecture 2 run (plain ResNet-18 + BCE):
    1. Class- and domain-balanced batches          (WeightedRandomSampler)
    2. DCON asymmetric dual-view augmentation      (weak view + strong Global-Local Style view)
    3. Feature-level style perturbation            (MixStyle after layer1 and layer2)
    4. DAFC dual-attention feature calibration     (channel + spatial attention, residual)
    5. Uncertainty-weighted calibration loss       (Aegis UFA idea: align strong -> weak features,
                                                    weighting the most shifted locations more)
    6. Prediction consistency between the two views
    7. Supervised contrastive loss with a warm-up ramp and cross-domain positives
    8. EMA weight averaging (a cheap form of SWA, a strong domain-generalization baseline)
    9. Evaluation as in the base paper: AUROC + 95% CI, sensitivity/specificity at 0.5 and at a
       threshold chosen on source validation, balanced accuracy, and F1 over 1,000 balanced
       random under-samplings. Optional AdaBN row (re-estimates BatchNorm statistics on the
       unlabelled target images; transductive, so report it separately).

Variants (each adds one switch, for the ablation table):
    erm        weak augmentation only, BCE                       (baseline)
    erm_bal    + class/domain-balanced sampling
    dcon       + strong GLS view, BCE on both views, consistency
    dcon_style + MixStyle feature perturbation
    dcon_dafc  + DAFC module and uncertainty-weighted calibration loss
    full       + supervised contrastive loss and EMA            (improved Architecture 2)

Examples:
    python 30_train_arch2_improved.py --variant full --seeds 0 1 2
    python 30_train_arch2_improved.py --variant all  --seeds 0 1 2 --target-split all
    python 30_train_arch2_improved.py --variant full --adabn
    # Colab, with the Windows paths in the manifest rewritten to Drive:
    python 30_train_arch2_improved.py --path-replace "C:\\projects\\FYP\\Techarch1" "/content/drive/MyDrive/Techarch1"
"""

from pathlib import Path
import argparse
import copy
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
OUTPUT_ROOT = ROOT / "outputs" / "30_arch2_improved"

LABEL_MAP = {"normal": 0, "tuberculosis": 1, "tb": 1, "0": 0, "1": 1}

# Each variant switches on one more component than the one before it.
VARIANTS = {
    "erm":        dict(balanced=False, strong=False, mixstyle=False, dafc=False, supcon=False, ema=False),
    "erm_bal":    dict(balanced=True,  strong=False, mixstyle=False, dafc=False, supcon=False, ema=False),
    "dcon":       dict(balanced=True,  strong=True,  mixstyle=False, dafc=False, supcon=False, ema=False),
    "dcon_style": dict(balanced=True,  strong=True,  mixstyle=True,  dafc=False, supcon=False, ema=False),
    "dcon_dafc":  dict(balanced=True,  strong=True,  mixstyle=True,  dafc=True,  supcon=False, ema=False),
    "full":       dict(balanced=True,  strong=True,  mixstyle=True,  dafc=True,  supcon=True,  ema=True),
}


# =========================================================
# 1. REPRODUCIBILITY AND SMALL HELPERS
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_grad_scaler(enabled):
    # torch >= 2.3 has torch.amp.GradScaler("cuda"); older versions only torch.cuda.amp.
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def to_label(value):
    key = str(value).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"Unexpected label: {value!r}")
    return LABEL_MAP[key]


# =========================================================
# 2. DATA: load once into memory, then augment on the fly
# =========================================================

def load_split_frames(args):
    df = pd.read_csv(args.manifest)
    required = {"image_id", args.domain_col, "label", "split", args.view_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    if "views_valid" in df.columns:
        df = df[df["views_valid"].astype(str).str.lower().eq("true")].copy()

    if args.path_replace:
        old, new = args.path_replace
        df[args.view_col] = df[args.view_col].astype(str).str.replace(old, new, regex=False)
        if new.startswith("/"):
            df[args.view_col] = df[args.view_col].str.replace("\\", "/", regex=False)

    df["y"] = df["label"].map(to_label)
    in_source = df[args.domain_col].isin(args.source)
    in_target = df[args.domain_col].isin(args.target)

    train = df[in_source & (df["split"] == "train")].copy()
    val = df[in_source & (df["split"] == "validation")].copy()
    if args.target_split == "all":
        test = df[in_target].copy()          # the whole unseen domain
    else:
        test = df[in_target & (df["split"] == "test")].copy()

    for name, frame in [("source train", train), ("source validation", val), ("target test", test)]:
        if frame.empty:
            raise ValueError(f"No rows for {name}. Check --source/--target and the split column.")
        if frame["y"].nunique() < 2:
            raise ValueError(f"{name} has only one class; AUROC and SupCon need both.")

    # Leakage guard: no target image may appear in source train/validation.
    assert set(train["image_id"]).isdisjoint(test["image_id"])
    assert set(val["image_id"]).isdisjoint(test["image_id"])

    if args.limit:                           # smoke tests only
        train, val, test = [f.groupby("y", group_keys=False).head(args.limit) for f in (train, val, test)]

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


_IMAGE_CACHE = {}

def load_images(paths, size):
    """Read every image once, resize to size x size, keep as uint8 in RAM.
    3,800 images x 224 x 224 is about 190 MB, and it removes disk reads from every epoch."""
    out = np.zeros((len(paths), size, size), np.uint8)
    for i, p in enumerate(paths):
        key = (p, size)
        if key not in _IMAGE_CACHE:
            with Image.open(p) as im:
                im = im.convert("L").resize((size, size), Image.BILINEAR)
                _IMAGE_CACHE[key] = np.asarray(im, np.uint8)
        out[i] = _IMAGE_CACHE[key]
    return out


def random_bezier_lut(rng):
    """A random intensity curve through (0,0) and (1,1) with two random control points
    (the non-linear intensity transform used by DCON / Models Genesis).
    Returned as a 256-entry lookup table so it can be applied to a whole image at once."""
    p1, p2 = rng.random(2), rng.random(2)
    t = np.linspace(0, 1, 1000)
    pts = [np.zeros(2), p1, p2, np.ones(2)]
    curve = sum(
        math.comb(3, k) * ((1 - t) ** (3 - k))[:, None] * (t ** k)[:, None] * pts[k][None]
        for k in range(4)
    )
    xs, ys = curve[:, 0], curve[:, 1]
    order = np.argsort(xs)
    lut = np.interp(np.linspace(0, 1, 256), xs[order], ys[order])
    return torch.from_numpy(lut.astype(np.float32))


class GlobalLocalStyle:
    """DCON 'Global-Local Stylized' (GLS) appearance augmentation for the strong view.

    Simulates what changes between hospitals (exposure, contrast curve, detector noise,
    sharpness) while keeping the anatomy and the lung mask fixed:
      - global: random brightness / contrast / gamma
      - local : two different random intensity curves blended with a smooth random map,
                so different parts of the lung get different 'styles'
      - blur or sharpen, and Gaussian noise
    """

    def __init__(self, rng):
        self.rng = rng

    def __call__(self, x, mask):
        r = self.rng
        # Global brightness, contrast, gamma.
        mean = x[mask].mean() if mask.any() else x.mean()
        x = (x - mean) * r.uniform(0.7, 1.3) + mean + r.uniform(-0.1, 0.1)
        x = x.clamp(0, 1) ** r.uniform(0.6, 1.6)

        # Local style: blend two random Bezier curves with a smooth spatial weight map.
        if r.random() < 0.8:
            idx = (x.clamp(0, 1) * 255).long()
            a, b = random_bezier_lut(r)[idx], random_bezier_lut(r)[idx]
            g = int(r.integers(2, 6))
            w = torch.rand(1, 1, g, g, generator=None)
            w = F.interpolate(w, size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
            x = w * a + (1 - w) * b

        # Blur or sharpen.
        if r.random() < 0.3:
            x = TF.gaussian_blur(x, kernel_size=5, sigma=float(r.uniform(0.3, 1.2)))
        elif r.random() < 0.3:
            blurred = TF.gaussian_blur(x, kernel_size=5, sigma=1.0)
            x = x + float(r.uniform(0.3, 1.0)) * (x - blurred)

        # Detector noise.
        if r.random() < 0.3:
            x = x + torch.randn_like(x) * float(r.uniform(0.005, 0.03))

        x = x.clamp(0, 1)
        return x * mask                      # keep the background outside the lungs at 0


class TwoViewDataset(Dataset):
    """Returns (weak view, strong view, label, domain index).

    Both views come from ONE geometric transform, so they are pixel-aligned; only their
    appearance differs. That alignment is what lets the calibration loss compare the
    two feature maps location by location."""

    def __init__(self, images, labels, domains, training, strong, use_mask):
        self.images, self.labels, self.domains = images, labels, domains
        self.training, self.strong, self.use_mask = training, strong, use_mask
        # Seeded from torch (set by set_seed), so the augmentations repeat run to run.
        self.rng = np.random.default_rng(torch.initial_seed() % 2**32)
        self.gls = GlobalLocalStyle(self.rng)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).float().div(255)[None]       # (1, H, W) in [0, 1]

        if self.training:
            # Small shared geometric change (no horizontal flip: it would move the heart).
            x = TF.affine(
                x,
                angle=float(self.rng.uniform(-7, 7)),
                translate=[int(self.rng.integers(-11, 12)), int(self.rng.integers(-11, 12))],
                scale=float(self.rng.uniform(0.92, 1.08)),
                shear=[0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0.0,
            )
            # Weak view: only a mild global intensity change.
            weak = (x * float(self.rng.uniform(0.95, 1.05))).clamp(0, 1)
        else:
            weak = x

        mask = (x > 0) if self.use_mask else torch.ones_like(x, dtype=torch.bool)
        strong = self.gls(x.clone(), mask) if (self.training and self.strong) else weak

        norm = lambda t: (t - 0.5) / 0.5
        return norm(weak), norm(strong), torch.tensor(self.labels[i], dtype=torch.float32), \
            torch.tensor(self.domains[i], dtype=torch.long)


def worker_init(worker_id):
    # Give every DataLoader worker its own random stream for the augmentations.
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)
    info.dataset.gls = GlobalLocalStyle(info.dataset.rng)


def balanced_sampler(labels, domains):
    """Every (domain, class) group gets the same total sampling weight, so each batch
    holds Normal and TB images from every source domain in roughly equal numbers.
    SupCon needs this: with 83% TB, a Normal anchor often has no positive in the batch."""
    groups = pd.Series(list(zip(domains, labels)))
    counts = groups.map(groups.value_counts())
    weights = torch.tensor((1.0 / counts).to_numpy(), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)


# =========================================================
# 3. MODEL: ResNet-18 + MixStyle + DAFC
# =========================================================

class MixStyle(nn.Module):
    """Feature-level style perturbation (Zhou et al., ICLR 2021).

    Early CNN feature statistics (per-channel mean and std) mostly encode 'style'
    (contrast, texture, scanner). Mixing them between images in a batch creates new
    styles during training, so the classifier cannot rely on them. Off at test time."""

    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)
        self.enabled = True

    def forward(self, x):
        if not (self.training and self.enabled) or random.random() > self.p:
            return x
        dtype = x.dtype
        x = x.float()
        b = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True).detach()
        sig = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt().detach()
        lam = self.beta.sample((b, 1, 1, 1)).to(x.device)
        perm = torch.randperm(b, device=x.device)
        mu_mix = lam * mu + (1 - lam) * mu[perm]
        sig_mix = lam * sig + (1 - lam) * sig[perm]
        return (((x - mu) / sig) * sig_mix + mu_mix).to(dtype)


class DAFC(nn.Module):
    """Dual-Attention Feature Calibration (inspired by Aegis).

    Channel attention decides WHICH feature channels to trust; spatial attention decides
    WHERE in the lung to look. The result is added back residually with a learnable gate
    that starts at 0, so training begins from the plain ResNet features and the module
    only takes over as far as it helps."""

    def __init__(self, channels=512, reduction=16):
        super().__init__()
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, f):
        ca = torch.sigmoid(
            self.channel_mlp(F.adaptive_avg_pool2d(f, 1)) + self.channel_mlp(F.adaptive_max_pool2d(f, 1))
        )
        g = f * ca
        sa = torch.sigmoid(self.spatial(torch.cat([g.mean(1, keepdim=True), g.amax(1, keepdim=True)], 1)))
        return f + self.gate * (g * sa)


class Arch2Net(nn.Module):
    def __init__(self, use_mixstyle, use_dafc, dropout=0.3, pretrained=True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)

        # Grayscale first convolution initialised from the mean of the RGB filters (as in Arch 1).
        conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv.weight.copy_(net.conv1.weight.mean(dim=1, keepdim=True))

        self.stem = nn.Sequential(conv, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.style1 = MixStyle() if use_mixstyle else nn.Identity()
        self.style2 = MixStyle() if use_mixstyle else nn.Identity()
        self.dafc = DAFC(512) if use_dafc else nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 1))
        self.projection = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))

    def forward(self, x):
        x = self.style1(self.layer1(self.stem(x)))
        x = self.style2(self.layer2(x))
        fmap = self.dafc(self.layer4(self.layer3(x)))          # (B, 512, 7, 7) calibrated
        feat = F.adaptive_avg_pool2d(fmap, 1).flatten(1)        # (B, 512)
        return {
            "logits": self.classifier(feat).squeeze(1),
            "feat": feat,
            "fmap": fmap,
            "proj": self.projection(feat),
        }


class EMA:
    """Exponential moving average of the weights (and BatchNorm buffers).
    Averaging along the training path lands in a flatter minimum, which transfers better
    to unseen domains (the idea behind SWA / SWAD)."""

    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))   # warm start
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


# =========================================================
# 4. LOSSES
# =========================================================

def supcon_loss(z, y, d, temperature=0.1, cross_domain_weight=2.0):
    """Supervised contrastive loss (Khosla et al., 2020) over both views.

    Positives = same class (including the other view of the same image).
    Positives from a DIFFERENT domain get a higher weight, which directly asks the network
    to map 'TB from hospital A' next to 'TB from hospital B'. With a single source domain
    this reduces to the standard SupCon loss."""
    z = F.normalize(z.float(), dim=1)
    n = z.size(0)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z @ z.T / temperature).masked_fill(self_mask, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    pos = (y[:, None] == y[None, :]) & ~self_mask
    w = pos.float() * (1 + (cross_domain_weight - 1) * (d[:, None] != d[None, :]).float())
    valid = w.sum(1) > 0
    if not valid.any():
        return z.sum() * 0
    loss = -(w * log_prob).sum(1) / w.sum(1).clamp_min(1e-8)
    return loss[valid].mean()


def calibration_loss(f_strong, f_weak, tau=0.5):
    """Uncertainty-weighted feature alignment (the UFA idea from Aegis).

    For each of the 7x7 locations, measure how far the strong-view feature drifted from
    the weak-view feature (1 - cosine similarity). Locations that drifted most are the
    ones most affected by the simulated domain shift, so they get the largest weight.
    The weak view is the target (no gradient), so the strong view moves towards it."""
    fs = F.normalize(f_strong.float().flatten(2), dim=1)          # (B, C, HW)
    fw = F.normalize(f_weak.float().detach().flatten(2), dim=1)
    dist = 1 - (fs * fw).sum(1)                                   # (B, HW)
    weight = torch.softmax(dist.detach() / tau, dim=1) * dist.size(1)
    return (weight * dist).mean()


def consistency_loss(logit_strong, logit_weak):
    """The strong view should give the same TB probability as the weak view."""
    return F.binary_cross_entropy_with_logits(logit_strong.float(), torch.sigmoid(logit_weak.float()).detach())


def balanced_bce(logits, y):
    """BCE where Normal and TB each contribute half, whatever their counts.
    Used for checkpoint selection, so an imbalanced validation set cannot reward
    'always predict TB'."""
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pos, neg = y == 1, y == 0
    return 0.5 * (loss[pos].mean() + loss[neg].mean())


# =========================================================
# 5. EVALUATION
# =========================================================

@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    logits, labels = [], []
    for weak, _, y, _ in loader:
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(weak.to(device, non_blocking=True))
        logits.append(out["logits"].float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


@torch.no_grad()
def adabn(model, loader, device, use_amp):
    """AdaBN: recompute BatchNorm statistics on the unlabelled target images.
    No labels are used, but the target images are, so this is test-time adaptation,
    not pure domain generalization. Report it as its own row."""
    m = copy.deepcopy(model)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None              # cumulative average over all target batches
            mod.train()
    for weak, _, _, _ in loader:
        with torch.autocast(device_type="cuda", enabled=use_amp):
            m(weak.to(device))
    m.eval()
    return m


def metrics_at(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(threshold=float(threshold), accuracy=(tp + tn) / len(y), balanced_accuracy=(sens + spec) / 2,
                sensitivity=sens, specificity=spec, f1=float(f1_score(y, pred, zero_division=0)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def undersampled_f1(y, p, threshold, draws=1000, seed=0):
    """Base-paper protocol: randomly under-sample the larger class to the size of the
    smaller one, compute F1, repeat 1,000 times, report mean and std.
    This removes the effect of class prevalence on F1."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = min(len(pos), len(neg))
    scores = []
    for _ in range(draws):
        idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
        scores.append(f1_score(y[idx], (p[idx] >= threshold).astype(int), zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def bootstrap_auroc_ci(y, p, draws=1000, seed=0):
    """95% CI for AUROC; resamples each class separately so every draw has both classes."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(draws):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def full_report(y_test, p_test, threshold, domains=None):
    report = dict(
        auroc=float(roc_auc_score(y_test, p_test)),
        auroc_ci95=bootstrap_auroc_ci(y_test, p_test),
        auprc=float(average_precision_score(y_test, p_test)),
        at_0_5=metrics_at(y_test, p_test, 0.5),
        at_val_threshold=metrics_at(y_test, p_test, threshold),
    )
    report["f1_undersampled_mean"], report["f1_undersampled_std"] = undersampled_f1(y_test, p_test, threshold)
    report["f1_undersampled_0_5_mean"], report["f1_undersampled_0_5_std"] = undersampled_f1(y_test, p_test, 0.5)
    if domains is not None and len(np.unique(domains)) > 1:
        report["per_domain_auroc"] = {
            str(dname): float(roc_auc_score(y_test[domains == dname], p_test[domains == dname]))
            for dname in np.unique(domains) if len(np.unique(y_test[domains == dname])) == 2
        }
    return report


# =========================================================
# 6. TRAINING ONE (variant, seed)
# =========================================================

def train_and_evaluate(args, variant, seed, frames, out_dir):
    cfg = VARIANTS[variant]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    run_dir = out_dir / f"{variant}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = frames
    domain_index = {d: i for i, d in enumerate(sorted(set(train_df[args.domain_col])))}
    use_mask = args.view_col == "lung_view"

    def make_ds(frame, training):
        imgs = load_images(frame[args.view_col].tolist(), args.image_size)
        doms = frame[args.domain_col].map(lambda d: domain_index.get(d, -1)).to_numpy()
        return TwoViewDataset(imgs, frame["y"].to_numpy(), doms, training, cfg["strong"], use_mask)

    train_ds, val_ds, test_ds = make_ds(train_df, True), make_ds(val_df, False), make_ds(test_df, False)
    loader_kw = dict(num_workers=args.num_workers, pin_memory=use_amp,
                     worker_init_fn=worker_init if args.num_workers > 0 else None)
    if cfg["balanced"]:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, drop_last=True,
                                  sampler=balanced_sampler(train_ds.labels, train_ds.domains), **loader_kw)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, **loader_kw)

    model = Arch2Net(cfg["mixstyle"], cfg["dafc"], pretrained=not args.no_pretrained).to(device)
    ema = EMA(model, args.ema_decay) if cfg["ema"] else None

    # Without the balanced sampler, fall back to Arch 1's class weighting.
    n_pos, n_neg = int(train_ds.labels.sum()), int((train_ds.labels == 0).sum())
    pos_weight = None if cfg["balanced"] else torch.tensor([n_neg / max(n_pos, 1)], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    def lr_lambda(step):                      # linear warm-up, then cosine decay
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_grad_scaler(use_amp)

    print(f"\n=== {variant} | seed {seed} | train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)} "
          f"| device {device} | components {cfg}")

    best_val, best_epoch, stale, history = float("inf"), 0, 0, []
    ckpt_path = run_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums = dict(total=0.0, bce=0.0, cons=0.0, cal=0.0, supcon=0.0)
        n_seen = 0
        # SupCon weight ramps from 0 to its full value over the first epochs, so the
        # classifier settles before the representation is pulled around.
        ramp = min(1.0, epoch / max(1, args.supcon_ramp_epochs))

        for weak, strong, y, d in train_loader:
            weak, strong = weak.to(device, non_blocking=True), strong.to(device, non_blocking=True)
            y, d = y.to(device), d.to(device)
            b = y.size(0)

            with torch.autocast(device_type="cuda", enabled=use_amp):
                if cfg["strong"]:
                    out = model(torch.cat([weak, strong], 0))          # one pass: BatchNorm sees both styles
                    lw, ls = out["logits"][:b], out["logits"][b:]
                    fw, fs = out["fmap"][:b], out["fmap"][b:]
                    zw, zs = out["proj"][:b], out["proj"][b:]
                else:
                    out = model(weak)
                    lw, fw, zw = out["logits"], out["fmap"], out["proj"]

            bce_fn = lambda logit: F.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pos_weight)
            bce = bce_fn(lw)
            loss = bce
            cons = cal = sc = torch.zeros((), device=device)
            if cfg["strong"]:
                bce = 0.5 * (bce + bce_fn(ls))
                cons = consistency_loss(ls, lw)
                loss = bce + args.lambda_cons * cons
            if cfg["dafc"]:
                cal = calibration_loss(fs, fw)
                loss = loss + args.lambda_cal * cal
            if cfg["supcon"]:
                z = torch.cat([zw, zs], 0) if cfg["strong"] else zw
                yy = torch.cat([y, y], 0) if cfg["strong"] else y
                dd = torch.cat([d, d], 0) if cfg["strong"] else d
                sc = supcon_loss(z, yy, dd, args.temperature, args.cross_domain_weight)
                loss = loss + ramp * args.lambda_supcon * sc

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema:
                ema.update(model)

            n_seen += b
            for k, v in zip(sums, [loss, bce, cons, cal, sc]):
                sums[k] += float(v.detach()) * b

        eval_model = ema.model if ema else model
        val_logits, val_y = predict(eval_model, val_loader, device, use_amp)
        val_loss = float(balanced_bce(val_logits, val_y))
        val_auc = float(roc_auc_score(val_y.numpy(), val_logits.numpy()))
        row = dict(epoch=epoch, **{f"train_{k}": v / n_seen for k, v in sums.items()},
                   val_balanced_bce=val_loss, val_auroc=val_auc, seconds=time.time() - t0)
        history.append(row)
        print(f"ep {epoch:3d} | loss {row['train_total']:.4f} (bce {row['train_bce']:.3f} cons {row['train_cons']:.3f} "
              f"cal {row['train_cal']:.3f} supcon {row['train_supcon']:.3f}) | val bal-BCE {val_loss:.4f} "
              f"| val AUROC {val_auc:.3f} | {row['seconds']:.0f}s")

        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save({"model": eval_model.state_dict(), "epoch": epoch, "variant": variant, "seed": seed,
                        "config": cfg, "args": {k: str(v) for k, v in vars(args).items()}}, ckpt_path)
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping")
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # ---- Final evaluation: the checkpoint and threshold were chosen on source validation only ----
    best = Arch2Net(cfg["mixstyle"], cfg["dafc"], pretrained=False).to(device)
    best.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])

    val_logits, val_y = predict(best, val_loader, device, use_amp)
    pv, yv = torch.sigmoid(val_logits).numpy(), val_y.numpy().astype(int)
    fpr, tpr, thr = roc_curve(yv, pv)
    threshold = float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))     # Youden's J on source validation

    test_logits, test_y = predict(best, test_loader, device, use_amp)
    pt, yt = torch.sigmoid(test_logits).numpy(), test_y.numpy().astype(int)
    test_domains = test_df[args.domain_col].to_numpy()
    if args.group_col and args.group_col in test_df.columns:
        test_domains = test_df[args.group_col].astype(str).to_numpy()

    result = dict(variant=variant, seed=seed, best_epoch=best_epoch, best_val_balanced_bce=best_val,
                  val_threshold=threshold, n_train=len(train_ds), n_val=len(val_ds), n_test=len(test_ds),
                  n_test_normal=int((yt == 0).sum()), n_test_tb=int((yt == 1).sum()),
                  test=full_report(yt, pt, threshold, test_domains))

    if args.adabn:
        adapted = adabn(best, test_loader, device, use_amp)
        a_logits, _ = predict(adapted, test_loader, device, use_amp)
        result["test_adabn"] = full_report(yt, torch.sigmoid(a_logits).numpy(), threshold, test_domains)

    pd.DataFrame({"image_id": test_df["image_id"], "domain": test_df[args.domain_col],
                  "label": yt, "probability": pt}).to_csv(run_dir / "test_predictions.csv", index=False)
    with open(run_dir / "result.json", "w") as f:
        json.dump(result, f, indent=1)

    t = result["test"]
    print(f"TEST ({', '.join(args.target)}) | AUROC {t['auroc']:.4f} CI {t['auroc_ci95'][0]:.3f}-{t['auroc_ci95'][1]:.3f} "
          f"| at val threshold {threshold:.3f}: sens {t['at_val_threshold']['sensitivity']:.3f} "
          f"spec {t['at_val_threshold']['specificity']:.3f} bal-acc {t['at_val_threshold']['balanced_accuracy']:.3f} "
          f"| F1 (balanced under-sampling) {t['f1_undersampled_mean']:.3f} +/- {t['f1_undersampled_std']:.3f}")
    a = t["at_0_5"]
    print(f"TEST at 0.5 | accuracy {a['accuracy']:.4f} | F1 {a['f1']:.4f} | sensitivity {a['sensitivity']:.4f} "
          f"| specificity {a['specificity']:.4f} | balanced acc {a['balanced_accuracy']:.4f} "
          f"| F1 (balanced under-sampling) {t['f1_undersampled_0_5_mean']:.4f} | confusion TN={a['tn']} FP={a['fp']} FN={a['fn']} TP={a['tp']}")
    return result


# =========================================================
# 7. SUMMARY TABLE (mean +/- std over seeds)
# =========================================================

def summarise(results, out_dir):
    rows = []
    for r in results:
        for key, name in [("test", "DG"), ("test_adabn", "DG + AdaBN")]:
            if key not in r:
                continue
            t = r[key]
            rows.append(dict(variant=r["variant"], setting=name, seed=r["seed"],
                             auroc=t["auroc"], auprc=t["auprc"],
                             acc_0_5=t["at_0_5"]["accuracy"], f1_0_5=t["at_0_5"]["f1"],
                             f1_undersampled_0_5=t.get("f1_undersampled_0_5_mean", float("nan")),
                             sens_0_5=t["at_0_5"]["sensitivity"], spec_0_5=t["at_0_5"]["specificity"],
                             bal_acc_0_5=t["at_0_5"]["balanced_accuracy"],
                             sens_val_thr=t["at_val_threshold"]["sensitivity"],
                             spec_val_thr=t["at_val_threshold"]["specificity"],
                             bal_acc_val_thr=t["at_val_threshold"]["balanced_accuracy"],
                             f1_undersampled=t["f1_undersampled_mean"]))
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_dir / "all_runs.csv", index=False)
    metrics = [c for c in per_run.columns if c not in ("variant", "setting", "seed")]
    order = {v: i for i, v in enumerate(VARIANTS)}
    summary = (per_run.groupby(["variant", "setting"])[metrics].agg(["mean", "std"])
               .sort_index(key=lambda idx: idx.map(lambda v: order.get(v, 99)) if idx.name == "variant" else idx))
    table = pd.DataFrame(index=summary.index)
    for m in metrics:
        mean, std = summary[(m, "mean")] * 100, summary[(m, "std")].fillna(0) * 100
        table[m] = mean.map("{:.2f}".format) + " ± " + std.map("{:.2f}".format)
    table.to_csv(out_dir / "summary.csv")
    print("\n================ SUMMARY (percent, mean ± std over seeds) ================")
    print(table.to_string())
    print("\nSaved:", out_dir / "summary.csv")


# =========================================================
# 8. COMMAND LINE
# =========================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--source", nargs="+", default=["Domain1"], help="training domain(s)")
    p.add_argument("--target", nargs="+", default=["Domain2"], help="unseen test domain(s)")
    p.add_argument("--target-split", choices=["test", "all"], default="test",
                   help="'test' = target test split only (as in Arch 1); 'all' = every target image")
    p.add_argument("--domain-col", default="domain")
    p.add_argument("--group-col", default=None, help="optional column for per-group AUROC, e.g. 'source'")
    p.add_argument("--view-col", default="lung_view", choices=["lung_view", "original_view"])
    p.add_argument("--variant", default="full", choices=list(VARIANTS) + ["all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda-cons", type=float, default=0.5)
    p.add_argument("--lambda-cal", type=float, default=0.5)
    p.add_argument("--lambda-supcon", type=float, default=0.2)
    p.add_argument("--supcon-ramp-epochs", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--cross-domain-weight", type=float, default=2.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--adabn", action="store_true", help="also report the AdaBN (test-time BatchNorm) row")
    p.add_argument("--num-workers", type=int, default=0, help="0 is safest on Windows; 2-4 on Linux/Colab")
    p.add_argument("--path-replace", nargs=2, metavar=("OLD", "NEW"), default=None,
                   help="rewrite the start of image paths in the manifest, e.g. Windows -> Colab Drive")
    p.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests without internet)")
    p.add_argument("--limit", type=int, default=0, help="keep only N images per class per split (smoke tests)")
    return p.parse_args(argv)


def rescore_if_old(result_path):
    """Runs saved by an older version of this script lack newer metrics. Recompute the
    test metrics from the saved test_predictions.csv and the saved validation threshold,
    so no retraining is needed. (AdaBN rows cannot be rescored this way and are kept.)"""
    result = json.loads(result_path.read_text())
    if "f1_undersampled_0_5_mean" in result["test"]:
        return result
    preds = pd.read_csv(result_path.parent / "test_predictions.csv")
    y, p = preds["label"].to_numpy().astype(int), preds["probability"].to_numpy()
    groups = preds["domain"].astype(str).to_numpy()
    result["test"] = full_report(y, p, result["val_threshold"], groups)
    result_path.write_text(json.dumps(result, indent=1))
    print(f"  rescored with the current metrics: {result_path}")
    return result


def main(argv=None):
    args = parse_args(argv)
    frames = load_split_frames(args)
    for name, f in zip(["source train", "source validation", "target test"], frames):
        print(f"{name:18s}: {len(f):5d} images | Normal {int((f.y == 0).sum()):5d} | TB {int((f.y == 1).sum()):5d}")

    experiment = f"{'+'.join(args.source)}_to_{'+'.join(args.target)}_{args.target_split}_{args.view_col}"
    out_dir = args.output / experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    results = []
    for variant in variants:
        for seed in args.seeds:
            done = out_dir / f"{variant}_seed{seed}" / "result.json"
            if done.exists():                 # resume: skip runs that already finished
                print(f"already finished: {done}")
                results.append(rescore_if_old(done))
                continue
            results.append(train_and_evaluate(args, variant, seed, frames, out_dir))
    summarise(results, out_dir)


if __name__ == "__main__":
    main()
