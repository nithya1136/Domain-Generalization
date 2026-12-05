
from pathlib import Path
import importlib.util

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

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"

ORIGINAL_CHECKPOINT = (
    ROOT / "outputs" / "16_ablation_original_only"
    / "original_only_best.pt"
)
LUNG_CHECKPOINT = (
    ROOT / "outputs" / "17_ablation_lung_only"
    / "lung_only_best.pt"
)

OUTPUT_DIR = ROOT / "outputs" / "18_threshold_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_module(
    "threshold_dataset",
    ROOT / "12_dual_view_dataset.py",
)
backbone_module = load_module(
    "threshold_backbone",
    ROOT / "13_shared_resnet18.py",
)

DualViewChestXrayDataset = dataset_module.DualViewChestXrayDataset
SharedResNet18 = backbone_module.SharedResNet18


# --------------------------------------------------
# 2. Recreate the exact ablation model architectures
# --------------------------------------------------
class OriginalOnlyModel(nn.Module):
    def __init__(self, pretrained=False, dropout=0.3):
        super().__init__()
        self.backbone = SharedResNet18(pretrained=pretrained)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, original):
        original_features, _ = self.backbone(original, original)
        logits = self.classifier(original_features)
        return {
            "logits": logits,
            "original_features": original_features,
        }


class LungOnlyModel(nn.Module):
    def __init__(self, pretrained=False, dropout=0.3):
        super().__init__()
        self.backbone = SharedResNet18(pretrained=pretrained)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, lung):
        _, lung_features = self.backbone(lung, lung)
        return self.classifier(lung_features)


# --------------------------------------------------
# 3. Load datasets without augmentation
# --------------------------------------------------
def make_domain_dataset(split, domain):
    dataset = DualViewChestXrayDataset(
        manifest_path=MANIFEST,
        split=split,
        image_size=224,
    )

    dataset.df = (
        dataset.df[dataset.df["domain"] == domain]
        .reset_index(drop=True)
    )

    if dataset.df.empty:
        raise RuntimeError(
            f"No samples found for split={split}, domain={domain}"
        )

    print(
        f"{split} | {domain}: {len(dataset)} samples | "
        f"{dataset.df['label'].value_counts().to_dict()}"
    )
    return dataset


val_dataset = make_domain_dataset("validation", "Domain1")
test_dataset = make_domain_dataset("test", "Domain2")

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# --------------------------------------------------
# 4. Checkpoint loading and probability prediction
# --------------------------------------------------
def load_model(model_class, checkpoint_path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = model_class(pretrained=False).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, loader, model_type):
    all_ids = []
    all_labels = []
    all_probs = []

    model.eval()

    for batch in loader:
        original = batch["original"].to(DEVICE)
        lung = batch["lung"].to(DEVICE)
        labels = batch["label"].cpu().numpy()

        if model_type == "original":
            output = model(original)
            logits = output["logits"]
        else:
            logits = model(lung)

        probs = torch.sigmoid(logits.reshape(-1)).cpu().numpy()

        all_ids.extend(batch["image_id"])
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.tolist())

    return pd.DataFrame({
        "image_id": all_ids,
        "true_label": all_labels,
        "tb_probability": all_probs,
    })


# --------------------------------------------------
# 5. Choose threshold using source validation only
# --------------------------------------------------
def select_threshold(y_true, probabilities):
    # Candidate thresholds come only from validation predictions.
    unique_probs = np.unique(probabilities)
    candidates = np.concatenate((
        [0.0],
        (unique_probs[:-1] + unique_probs[1:]) / 2,
        [1.0],
    ))

    best_threshold = 0.5
    best_score = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        score = balanced_accuracy_score(y_true, predictions)

        # If tied, prefer the threshold closest to 0.5.
        if (
            score > best_score + 1e-12
            or (
                abs(score - best_score) <= 1e-12
                and abs(threshold - 0.5)
                < abs(best_threshold - 0.5)
            )
        ):
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


# --------------------------------------------------
# 6. Metrics
# --------------------------------------------------
def calculate_metrics(df, threshold, model_name, evaluation_set):
    y_true = df["true_label"].to_numpy(dtype=int)
    probabilities = df["tb_probability"].to_numpy()
    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "model": model_name,
        "evaluation_set": evaluation_set,
        "threshold": threshold,
        "samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": roc_auc_score(y_true, probabilities),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


# --------------------------------------------------
# 7. Analyse both models
# --------------------------------------------------
print("\nDevice:", DEVICE)
results = []

models = [
    (
        "Original-only",
        OriginalOnlyModel,
        ORIGINAL_CHECKPOINT,
        "original",
    ),
    (
        "Lung-only",
        LungOnlyModel,
        LUNG_CHECKPOINT,
        "lung",
    ),
]

for model_name, model_class, checkpoint_path, model_type in models:
    print(f"\n{'=' * 60}")
    print("MODEL:", model_name)
    print("=" * 60)

    model = load_model(model_class, checkpoint_path)

    val_predictions = predict(model, val_loader, model_type)
    test_predictions = predict(model, test_loader, model_type)

    threshold, validation_balanced_accuracy = select_threshold(
        val_predictions["true_label"].to_numpy(dtype=int),
        val_predictions["tb_probability"].to_numpy(),
    )

    print(f"Selected threshold: {threshold:.4f}")
    print(
        "Domain 1 validation balanced accuracy at selected threshold: "
        f"{validation_balanced_accuracy:.4f}"
    )

    # Save predictions for reproducibility and inspection.
    safe_name = model_name.lower().replace("-", "_").replace(" ", "_")
    val_predictions.to_csv(
        OUTPUT_DIR / f"{safe_name}_domain1_validation_predictions.csv",
        index=False,
    )
    test_predictions.to_csv(
        OUTPUT_DIR / f"{safe_name}_domain2_test_predictions.csv",
        index=False,
    )

    # Report both the standard threshold and the source-selected threshold.
    for threshold_name, used_threshold in [
        ("default_0.5", 0.5),
        ("domain1_validation_selected", threshold),
    ]:
        metric_row = calculate_metrics(
            test_predictions,
            used_threshold,
            model_name,
            threshold_name,
        )
        metric_row["selected_threshold"] = threshold
        metric_row["domain1_validation_balanced_accuracy"] = (
            validation_balanced_accuracy
        )
        results.append(metric_row)

        print(f"\nDomain 2 test — {threshold_name}")
        print(f"Threshold:          {used_threshold:.4f}")
        print(f"Accuracy:           {metric_row['accuracy']:.4f}")
        print(f"Balanced accuracy:  {metric_row['balanced_accuracy']:.4f}")
        print(f"Sensitivity:        {metric_row['sensitivity']:.4f}")
        print(f"Specificity:        {metric_row['specificity']:.4f}")
        print(f"F1:                 {metric_row['f1']:.4f}")
        print(f"AUROC:              {metric_row['auroc']:.4f}")
        print(
            f"TN={metric_row['TN']} FP={metric_row['FP']} "
            f"FN={metric_row['FN']} TP={metric_row['TP']}"
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------
# 8. Save combined report
# --------------------------------------------------
results_df = pd.DataFrame(results)
results_path = OUTPUT_DIR / "threshold_comparison_metrics.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

display_columns = [
    "model",
    "evaluation_set",
    "threshold",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "auroc",
    "FP",
    "FN",
]
print(results_df[display_columns].to_string(index=False))

print("\nResults saved to:", results_path)
print("Prediction files saved in:", OUTPUT_DIR)
