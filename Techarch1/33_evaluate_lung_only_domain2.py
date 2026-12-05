
from pathlib import Path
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


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "17_ablation_lung_only"
MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
CHECKPOINT_PATH = OUTPUT_DIR / "lung_only_best.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_module = load_module(
    "eval_lung_dataset",
    ROOT / "12_dual_view_dataset.py",
)
DualViewChestXrayDataset = dataset_module.DualViewChestXrayDataset

backbone_module = load_module(
    "eval_lung_backbone",
    ROOT / "13_shared_resnet18.py",
)
SharedResNet18 = backbone_module.SharedResNet18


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
        _, features = self.backbone(lung, lung)
        return self.classifier(features)


dataset = DualViewChestXrayDataset(MANIFEST, "test")
dataset.df = (
    dataset.df[dataset.df["domain"] == "Domain2"]
    .reset_index(drop=True)
)

if dataset.df.empty:
    raise RuntimeError("No Domain2 test samples found.")

print("Domain2 test samples:", len(dataset))
print("Class counts:", dataset.df["label"].value_counts().to_dict())

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

model = LungOnlyModel().to(DEVICE)
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

labels_all = []
probs_all = []
ids_all = []

with torch.no_grad():
    for batch in loader:
        lung = batch["lung"].to(DEVICE)
        labels = batch["label"].cpu().numpy().astype(int)

        logits = model(lung).reshape(-1)
        probs = torch.sigmoid(logits).cpu().numpy()

        labels_all.extend(labels)
        probs_all.extend(probs)
        ids_all.extend(batch["image_id"])

y_true = np.asarray(labels_all)
y_prob = np.asarray(probs_all)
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

print("\nLUNG-ONLY: DOMAIN2 TEST RESULTS")
for key, value in metrics.items():
    print(f"{key}: {value}")

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "domain2_test_metrics.csv",
    index=False,
)

pd.DataFrame({
    "image_id": ids_all,
    "true_label": y_true,
    "lung_tb_probability": y_prob,
    "predicted_label": y_pred,
}).to_csv(
    OUTPUT_DIR / "domain2_test_predictions.csv",
    index=False,
)

print("\nResults saved to:", OUTPUT_DIR)
