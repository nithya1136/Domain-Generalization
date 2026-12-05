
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


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "16_ablation_original_only"
MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
CHECKPOINT = OUTPUT_DIR / "original_only_best.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_module(
    "eval_original_dataset",
    ROOT / "12_dual_view_dataset.py",
)
DualViewChestXrayDataset = dataset_module.DualViewChestXrayDataset

backbone_module = load_module(
    "eval_shared_resnet18",
    ROOT / "13_shared_resnet18.py",
)
SharedResNet18 = backbone_module.SharedResNet18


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
        features, _ = self.backbone(original, original)
        return self.classifier(features)


# Load only the target-domain test split.
test_dataset = DualViewChestXrayDataset(MANIFEST, "test")
test_dataset.df = (
    test_dataset.df[test_dataset.df["domain"] == "Domain2"]
    .reset_index(drop=True)
)

if test_dataset.df.empty:
    raise RuntimeError("No Domain2 test samples found.")

print("Domain2 test samples:", len(test_dataset))
print("Class counts:", test_dataset.df["label"].value_counts().to_dict())

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

model = OriginalOnlyModel().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_labels = []
all_probs = []
all_ids = []

with torch.no_grad():
    for batch in test_loader:
        images = batch["original"].to(DEVICE)
        labels = batch["label"].cpu().numpy().astype(int)

        logits = model(images).reshape(-1)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_labels.extend(labels)
        all_probs.extend(probs)
        all_ids.extend(batch["image_id"])

y_true = np.asarray(all_labels)
y_prob = np.asarray(all_probs)
y_pred = (y_prob >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

metrics = {
    "samples": len(y_true),
    "threshold": 0.5,
    "accuracy": accuracy_score(y_true, y_pred),
    "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    "sensitivity": tp / max(tp + fn, 1),
    "specificity": tn / max(tn + fp, 1),
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "auroc": roc_auc_score(y_true, y_prob),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
}

print("\nORIGINAL-ONLY: DOMAIN2 TEST RESULTS")
for name, value in metrics.items():
    print(f"{name}: {value}")

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "domain2_test_metrics.csv",
    index=False,
)

pd.DataFrame({
    "image_id": all_ids,
    "true_label": y_true,
    "tb_probability": y_prob,
    "predicted_label": y_pred,
}).to_csv(
    OUTPUT_DIR / "domain2_test_predictions.csv",
    index=False,
)

print("\nSaved metrics and predictions to:", OUTPUT_DIR)
