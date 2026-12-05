"""
Architecture 1 evaluation: BCE + ACDSA and BCE + SupCon.

Evaluates Domain1 validation and Domain2 test using the project's
DualViewChestXrayDataset and JointLearningModel. Threshold = 0.5,
matching the supplied training scripts.
"""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
CHECKPOINTS = {
    "BCE_ACDSA": ROOT / "outputs" / "12_four_experiments" / "02_BCE_ACDSA" / "best_model.pt",
    "BCE_SupCon": ROOT / "outputs" / "12_four_experiments" / "03_BCE_SupCon_Run2" / "best_model.pt",
}
OUTPUT_DIR = ROOT / "outputs" / "13_architecture1_evaluation"
BATCH_SIZE = 16
NUM_WORKERS = 0
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_module(filename, module_name):
    path = ROOT / filename
    if not path.is_file():
        raise FileNotFoundError(f"Project module not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_project_classes():
    dataset_module = load_module("12_dual_view_dataset.py", "eval_dataset")
    model_module = load_module("15_joint_learning_model.py", "eval_model")
    return dataset_module.DualViewChestXrayDataset, model_module.JointLearningModel


def prepare_splits():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")
    df = pd.read_csv(MANIFEST)
    required = {"domain", "split", "label", "views_valid",
                "original_view", "lung_view", "image_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    valid = df["views_valid"].astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )
    df = df[valid].copy()

    # The supplied training scripts define Domain1 train/validation and
    # Domain2 test. They do not define a separate Domain1 test split.
    splits = {
        "Domain1_Validation": df[
            (df["domain"] == "Domain1") & (df["split"] == "validation")
        ].copy(),
        "Domain2_Test": df[
            (df["domain"] == "Domain2") & (df["split"] == "test")
        ].copy(),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_paths = {}
    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"No samples found for {name}. Check the manifest.")
        if not part["label"].isin(["Normal", "Tuberculosis"]).all():
            raise ValueError(f"Unexpected labels in {name}.")
        for col in ("original_view", "lung_view"):
            missing_files = ~part[col].map(lambda p: Path(str(p)).is_file())
            if missing_files.any():
                ids = part.loc[missing_files, "image_id"].head(5).tolist()
                raise FileNotFoundError(
                    f"{name}: missing files in {col}; example image IDs: {ids}"
                )
        path = OUTPUT_DIR / f"{name.lower()}_manifest.csv"
        part.to_csv(path, index=False)
        manifest_paths[name] = path
    return manifest_paths, splits


def create_loader(dataset_class, manifest_path, split_name):
    dataset = dataset_class(manifest_path=manifest_path, split=split_name)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    return dataset, loader


def load_model(model_class, checkpoint_path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=True
        )
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Unexpected checkpoint format in {checkpoint_path}; "
            "expected 'model_state_dict'."
        )

    # All model parameters are restored from the checkpoint. The SupCon
    # projection head is not needed for classification inference.
    model = model_class(pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict(model, loader):
    labels_all, probs_all = [], []
    model.eval()
    for batch in loader:
        original = batch["original"].to(DEVICE, dtype=torch.float32)
        lung = batch["lung"].to(DEVICE, dtype=torch.float32)
        labels = batch["label"].reshape(-1)
        output = model(original, lung)
        probs = torch.sigmoid(output["logits"].reshape(-1))
        labels_all.extend(labels.cpu().numpy().astype(int).tolist())
        probs_all.extend(probs.cpu().numpy().astype(float).tolist())
    return np.asarray(labels_all), np.asarray(probs_all)


def metrics_for(y_true, y_prob):
    y_pred = (y_prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")
    result = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1_score": f1_score(y_true, y_pred, zero_division=0),
        "AUROC": auroc,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "N_samples": int(len(y_true)),
    }
    return result, y_pred


def main():
    print("=" * 72)
    print("TECHNICAL ARCHITECTURE 1 - EVALUATION")
    print("Device:", DEVICE)
    print("Manifest:", MANIFEST)
    print("Fixed threshold:", THRESHOLD)
    print("Domain1 is evaluated on its validation split, not its training set.")

    DatasetClass, ModelClass = load_project_classes()
    manifest_paths, split_frames = prepare_splits()

    loaders = {}
    for name, path in manifest_paths.items():
        split_arg = "validation" if name == "Domain1_Validation" else "test"
        dataset, loader = create_loader(DatasetClass, path, split_arg)
        loaders[name] = loader
        print(f"{name}: {len(dataset)} images")

    rows, prediction_frames = [], []
    for model_name, checkpoint_path in CHECKPOINTS.items():
        print(f"\nEvaluating {model_name}: {checkpoint_path}")
        model, checkpoint = load_model(ModelClass, checkpoint_path)
        print("Checkpoint epoch:", checkpoint.get("epoch", "not recorded"))

        for split_name, loader in loaders.items():
            y_true, y_prob = predict(model, loader)
            result, y_pred = metrics_for(y_true, y_prob)
            rows.append({"Model": model_name, "Dataset": split_name, **result})

            frame = split_frames[split_name].copy().reset_index(drop=True)
            frame["true_label"] = y_true
            frame["predicted_label"] = y_pred
            frame["TB_probability"] = y_prob
            frame["threshold"] = THRESHOLD
            frame["model"] = model_name
            prediction_frames.append(frame)

            print(f"\n{split_name}")
            for key in ["Accuracy", "F1_score", "AUROC", "Sensitivity", "Specificity"]:
                value = result[key]
                print(f"{key:15s}: {value:.4f} ({value * 100:.2f}%)")
            print("Confusion matrix [[TN, FP], [FN, TP]]:",
                  [[result["TN"], result["FP"]], [result["FN"], result["TP"]]])

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = pd.DataFrame(rows)
    metrics_path = OUTPUT_DIR / "architecture1_comparison_metrics.csv"
    results.to_csv(metrics_path, index=False)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions_path = OUTPUT_DIR / "architecture1_all_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    cols = ["Model", "Dataset", "Accuracy", "F1_score", "AUROC",
            "Sensitivity", "Specificity"]
    display = results[cols].copy()
    for col in cols[2:]:
        display[col] = (display[col] * 100).round(2)
    print("\nFINAL COMPARISON (percentages)")
    print(display.to_string(index=False))
    print("\nSaved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)


if __name__ == "__main__":
    main()
