
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "outputs" / "18_threshold_analysis"
OUTPUT_DIR = INPUT_DIR / "probability_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "Original-only": (
        INPUT_DIR / "original_only_domain2_test_predictions.csv"
    ),
    "Lung-only": (
        INPUT_DIR / "lung_only_domain2_test_predictions.csv"
    ),
}

summary_rows = []

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, (model_name, path) in zip(axes, files.items()):
    df = pd.read_csv(path)

    normal_probs = df.loc[
        df["true_label"] == 0, "tb_probability"
    ]
    tb_probs = df.loc[
        df["true_label"] == 1, "tb_probability"
    ]

    ax.hist(
        normal_probs,
        bins=20,
        range=(0, 1),
        alpha=0.65,
        label="Normal",
    )
    ax.hist(
        tb_probs,
        bins=20,
        range=(0, 1),
        alpha=0.65,
        label="Tuberculosis",
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Threshold 0.5",
    )
    ax.set_title(model_name)
    ax.set_xlabel("Predicted TB probability")
    ax.set_ylabel("Number of images")
    ax.legend()
    ax.grid(alpha=0.2)

    summary_rows.append({
        "model": model_name,
        "normal_count": len(normal_probs),
        "tb_count": len(tb_probs),
        "normal_mean_probability": normal_probs.mean(),
        "normal_median_probability": normal_probs.median(),
        "normal_fraction_above_0.5": (normal_probs >= 0.5).mean(),
        "tb_mean_probability": tb_probs.mean(),
        "tb_median_probability": tb_probs.median(),
        "tb_fraction_above_0.5": (tb_probs >= 0.5).mean(),
    })

plt.tight_layout()
plot_path = OUTPUT_DIR / "domain2_probability_distributions.png"
plt.savefig(plot_path, dpi=200, bbox_inches="tight")
plt.close()

summary = pd.DataFrame(summary_rows)
summary_path = OUTPUT_DIR / "domain2_probability_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nPROBABILITY SUMMARY")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nPlot saved:", plot_path)
print("Summary saved:", summary_path)
