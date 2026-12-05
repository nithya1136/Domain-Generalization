
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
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

Dataset = dataset_module.DualViewChestXrayDataset
Model = model_module.ReliabilityAwareDualViewModel

MANIFEST = ROOT / "outputs/01_metadata/dual_view_splits.csv"
CHECKPOINT = (
    ROOT / "outputs/20_reliability_aware_fusion/"
    "checkpoints/radvc_best.pt"
)
OUT = ROOT / "outputs/20_reliability_aware_fusion/reports"
OUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
THRESHOLD = 0.5


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Select only the Domain 1 validation rows with valid paired views.
    df = pd.read_csv(MANIFEST)
    df = df[
        (df["domain"] == "Domain1")
        & (df["split"] == "validation")
        & (df["views_valid"].astype(str).str.lower() == "true")
    ].copy()

    if df.empty:
        raise ValueError("No Domain 1 validation samples found.")

    if df["label"].nunique() != 2:
        raise ValueError("Validation set must contain both classes.")

    # The dataset filters by split, so save this filtered manifest separately.
    eval_manifest = OUT / "domain1_validation_manifest.csv"
    df.to_csv(eval_manifest, index=False)

    dataset = Dataset(
        manifest_path=eval_manifest,
        split="validation",
        verify_paths=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # Load the saved best checkpoint; do not train again.
    model = Model(pretrained=False, dropout=0.3).to(device)
    checkpoint = torch.load(
        CHECKPOINT, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records = []

    with torch.no_grad():
        for batch in loader:
            original = batch["original"].to(device)
            lung = batch["lung"].to(device)
            labels = batch["label"].cpu().numpy()

            output = model(original, lung)
            probabilities = torch.sigmoid(
                output["logits"].view(-1)
            ).cpu().numpy()

            for i, probability in enumerate(probabilities):
                records.append({
                    "image_id": batch["image_id"][i],
                    "label": int(labels[i]),
                    "tb_probability": float(probability),
                    "prediction": int(probability >= THRESHOLD),
                })

    predictions = pd.DataFrame(records)
    y_true = predictions["label"].to_numpy()
    probabilities = predictions["tb_probability"].to_numpy()
    y_pred = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    metrics = {
        "evaluation": "Domain1 validation",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "threshold": THRESHOLD,
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": (
            float(roc_auc_score(y_true, probabilities))
            if len(np.unique(y_true)) == 2 else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    predictions.to_csv(
        OUT / "domain1_validation_predictions.csv", index=False
    )
    with open(OUT / "domain1_validation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nDomain 1 validation results (threshold=0.5)")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSaved metrics:", OUT / "domain1_validation_metrics.json")
    print("Saved predictions:", OUT / "domain1_validation_predictions.csv")


if __name__ == "__main__":
    main()
