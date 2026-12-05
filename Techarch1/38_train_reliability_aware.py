
from pathlib import Path
import json
import random
import shutil
import sys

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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from importlib.util import spec_from_file_location, module_from_spec


def load_module(name, filename):
    spec = spec_from_file_location(name, ROOT / filename)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_module(
    "dual_view_dataset", "12_dual_view_dataset.py"
)
model_module = load_module(
    "reliability_aware_model", "37_reliability_aware_model.py"
)

DualViewChestXrayDataset = dataset_module.DualViewChestXrayDataset
ReliabilityAwareDualViewModel = (
    model_module.ReliabilityAwareDualViewModel
)

MANIFEST = ROOT / "outputs/01_metadata/dual_view_splits.csv"
OUT = ROOT / "outputs/20_reliability_aware_fusion"
SPLIT_DIR = OUT / "manifests"
CKPT_DIR = OUT / "checkpoints"
REPORT_DIR = OUT / "reports"

for directory in (SPLIT_DIR, CKPT_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-4
PATIENCE = 4
THRESHOLD = 0.5
NUM_WORKERS = 0  # Safe default on Windows


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_split_manifest(df, domain, split, filename):
    subset = df[
        (df["domain"] == domain)
        & (df["split"] == split)
        & (df["views_valid"].astype(str).str.lower() == "true")
    ].copy()

    if subset.empty:
        raise ValueError(
            f"No valid rows for domain={domain}, split={split}"
        )

    path = SPLIT_DIR / filename
    subset.to_csv(path, index=False)
    return path, subset


def build_loader(path, split, shuffle):
    dataset = DualViewChestXrayDataset(
        manifest_path=path,
        split=split,
        verify_paths=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        original = batch["original"].to(device)
        lung = batch["lung"].to(device)
        labels = batch["label"].float().to(device).view(-1, 1)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(original, lung)
            loss = criterion(output["logits"], labels)

            if training:
                loss.backward()
                optimizer.step()

        n = labels.size(0)
        total_loss += loss.item() * n
        total_samples += n

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    rows = []

    for batch in loader:
        original = batch["original"].to(device)
        lung = batch["lung"].to(device)
        labels = batch["label"].cpu().numpy()

        output = model(original, lung)
        probabilities = torch.sigmoid(
            output["logits"].view(-1)
        ).cpu().numpy()

        gates = output["gate_weights"].cpu().numpy()

        for i, probability in enumerate(probabilities):
            rows.append({
                "image_id": batch["image_id"][i],
                "label": int(labels[i]),
                "tb_probability": float(probability),
                "prediction": int(probability >= THRESHOLD),
                "mean_original_gate": float(gates[i].mean()),
                "mean_lung_gate": float((1.0 - gates[i]).mean()),
            })

    return pd.DataFrame(rows)


def calculate_metrics(predictions):
    y_true = predictions["label"].to_numpy()
    probs = predictions["tb_probability"].to_numpy()
    y_pred = (probs >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0

    metrics = {
        "threshold": THRESHOLD,
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    metrics["auroc"] = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) == 2 else None
    )
    return metrics


def main():
    set_seed(SEED)

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    df = pd.read_csv(MANIFEST)

    required = {
        "original_view", "lung_view", "label",
        "domain", "split", "views_valid", "image_id"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    print("Full manifest domain/split counts:")
    print(pd.crosstab(df["domain"], df["split"]))

    train_path, train_rows = make_split_manifest(
        df, "Domain1", "train", "domain1_train.csv"
    )
    val_path, val_rows = make_split_manifest(
        df, "Domain1", "validation", "domain1_validation.csv"
    )
    test_path, test_rows = make_split_manifest(
        df, "Domain2", "test", "domain2_test.csv"
    )

    # Check that the intended protocol is possible before training.
    for name, rows in [
        ("Domain1 train", train_rows),
        ("Domain1 validation", val_rows),
        ("Domain2 test", test_rows),
    ]:
        if rows["label"].nunique() != 2:
            raise ValueError(
                f"{name} does not contain both classes. "
                f"Counts: {rows['label'].value_counts().to_dict()}"
            )
        print(f"\n{name}: {len(rows)} rows")
        print(rows["label"].value_counts().to_dict())

    train_ds, train_loader = build_loader(
        train_path, "train", shuffle=True
    )
    val_ds, val_loader = build_loader(
        val_path, "validation", shuffle=False
    )
    test_ds, test_loader = build_loader(
        test_path, "test", shuffle=False
    )

    # Class weighting is calculated from source training labels only.
    train_labels = train_ds.df["label"].map(
        DualViewChestXrayDataset.LABEL_MAP
    ).to_numpy()
    normal_count = int((train_labels == 0).sum())
    tb_count = int((train_labels == 1).sum())

    if normal_count == 0 or tb_count == 0:
        raise ValueError("Training set must contain both classes.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = ReliabilityAwareDualViewModel(
        pretrained=True, dropout=0.3
    ).to(device)

    pos_weight = torch.tensor(
        [normal_count / tb_count], dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = CKPT_DIR / "radvc_best.pt"
    print("\nStarting source-domain training...")

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss = run_epoch(
            model, val_loader, criterion, None, device
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "seed": SEED,
                "threshold": THRESHOLD,
            }, checkpoint_path)
            print("  Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "training_history.csv", index=False
    )

    # Restore best source-validation checkpoint before target evaluation.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    # Target domain is evaluated only after checkpoint selection is done.
    predictions = collect_predictions(model, test_loader, device)
    predictions.to_csv(
        REPORT_DIR / "domain2_test_predictions.csv", index=False
    )

    metrics = calculate_metrics(predictions)
    metrics["best_epoch"] = int(best_epoch)
    metrics["best_domain1_validation_loss"] = float(best_val_loss)
    metrics["device"] = str(device)
    metrics["test_domain"] = "Domain2"
    metrics["selection_domain"] = "Domain1 validation"
    metrics["model"] = "ReliabilityAwareDualViewModel"

    with open(REPORT_DIR / "domain2_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nFinal Domain 2 results (threshold=0.5)")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSaved files:")
    print("Checkpoint:", checkpoint_path)
    print("Metrics:", REPORT_DIR / "domain2_test_metrics.json")
    print("Predictions:", REPORT_DIR / "domain2_test_predictions.csv")
    print("History:", REPORT_DIR / "training_history.csv")


if __name__ == "__main__":
    main()
