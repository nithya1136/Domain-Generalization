
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from importlib.util import spec_from_file_location, module_from_spec


# --------------------------------------------------
# 1. Reproducibility and paths
# --------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "16_ablation_original_only"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
CHECKPOINT_PATH = OUTPUT_DIR / "original_only_best.pt"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"
REPORT_PATH = OUTPUT_DIR / "validation_report.txt"

BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-4
PATIENCE = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_module(
    "original_only_dataset",
    ROOT / "12_dual_view_dataset.py",
)
DualViewChestXrayDataset = dataset_module.DualViewChestXrayDataset


# --------------------------------------------------
# 2. Dataset: Domain 1 only
# --------------------------------------------------
def make_domain1_dataset(split):
    dataset = DualViewChestXrayDataset(
        manifest_path=MANIFEST,
        split=split,
        image_size=224,
    )

    # Essential: exclude Domain 2 from training and validation.
    dataset.df = (
        dataset.df[dataset.df["domain"] == "Domain1"]
        .reset_index(drop=True)
    )

    if dataset.df.empty:
        raise RuntimeError(
            f"No Domain1 samples found for split={split}. "
            "Check the manifest and split names."
        )

    print(
        f"{split} Domain1 samples: {len(dataset)} | "
        f"classes: {dataset.df['label'].value_counts().to_dict()}"
    )
    return dataset


train_dataset = make_domain1_dataset("train")
val_dataset = make_domain1_dataset("validation")

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
    generator=generator,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)


# --------------------------------------------------
# 3. Original-only model
# --------------------------------------------------
model_module = load_module(
    "original_only_model_source",
    ROOT / "13_shared_resnet18.py",
)
SharedResNet18 = model_module.SharedResNet18


class OriginalOnlyModel(nn.Module):
    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        self.backbone = SharedResNet18(pretrained=pretrained)

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, original):
        # The backbone's existing interface accepts two views.
        # Passing the original twice preserves its implementation;
        # only the original-view feature vector is classified.
        original_features, _ = self.backbone(original, original)
        logits = self.classifier(original_features)

        return {
            "logits": logits,
            "original_features": original_features,
        }


model = OriginalOnlyModel(pretrained=True).to(DEVICE)


# --------------------------------------------------
# 4. Loss and optimizer
# --------------------------------------------------
train_labels = train_dataset.df["label"].map(
    DualViewChestXrayDataset.LABEL_MAP
).to_numpy()

normal_count = int((train_labels == 0).sum())
tb_count = int((train_labels == 1).sum())

pos_weight = torch.tensor(
    [normal_count / max(tb_count, 1)],
    dtype=torch.float32,
    device=DEVICE,
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

print("Normal:", normal_count, "| TB:", tb_count)
print("Positive-class weight:", pos_weight.item())


# --------------------------------------------------
# 5. Evaluation
# --------------------------------------------------
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            original = batch["original"].to(DEVICE)
            labels = batch["label"].float().to(DEVICE)

            logits = model(original)["logits"].reshape(-1)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.cpu().numpy().astype(int))
            all_probs.extend(
                torch.sigmoid(logits).cpu().numpy()
            )

    y_true = np.asarray(all_labels)
    probs = np.asarray(all_probs)
    y_pred = (probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / max(tn + fp, 1)
    sensitivity = tp / max(tp + fn, 1)

    auc = (
        roc_auc_score(y_true, probs)
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# --------------------------------------------------
# 6. Training with early stopping
# --------------------------------------------------
best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_train_loss = 0.0

    for batch in train_loader:
        original = batch["original"].to(DEVICE)
        labels = batch["label"].float().to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(original)["logits"].reshape(-1)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * labels.size(0)

    train_loss = total_train_loss / len(train_dataset)
    metrics = evaluate(model, val_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        **{f"val_{k}": v for k, v in metrics.items()},
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {metrics['loss']:.4f} | "
        f"Val balanced acc: {metrics['balanced_accuracy']:.4f} | "
        f"Val sensitivity: {metrics['sensitivity']:.4f} | "
        f"Val specificity: {metrics['specificity']:.4f} | "
        f"Val AUROC: {metrics['auc']:.4f}"
    )

    if metrics["loss"] < best_val_loss:
        best_val_loss = metrics["loss"]
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "best_val_loss": best_val_loss,
            "seed": SEED,
            "experiment": "original_only",
        }, CHECKPOINT_PATH)

        print("  Best checkpoint saved.")
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping triggered.")
        break


# --------------------------------------------------
# 7. Save final validation results
# --------------------------------------------------
pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])

final_metrics = evaluate(model, val_loader)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(f"Best epoch: {best_epoch}\n")
    f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
    for key, value in final_metrics.items():
        f.write(f"{key}: {value}\n")

print("\nOriginal-only experiment complete.")
print("Best epoch:", best_epoch)
print("Checkpoint:", CHECKPOINT_PATH)
print("History:", HISTORY_PATH)
print("Validation report:", REPORT_PATH)
