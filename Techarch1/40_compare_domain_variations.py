
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "outputs/01_metadata/dual_view_splits.csv"

OUT = ROOT / "outputs/21_domain_variation"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CLASS = 20
SEED = 42

# Use the same evaluation split and the same number of images per class.
df = pd.read_csv(MANIFEST)
df = df[
    (df["split"] == "test")
    & (df["domain"].isin(["Domain1", "Domain2"]))
    & (df["label"].isin(["Normal", "Tuberculosis"]))
    & (df["original_exists"].astype(str).str.lower() == "true")
].copy()

# Resolve paths and retain only files that exist.
df["original_path"] = df["original_path"].astype(str)
df = df[df["original_path"].map(lambda p: Path(p).is_file())]

selected = []
for domain in ["Domain1", "Domain2"]:
    for label in ["Normal", "Tuberculosis"]:
        group = df[(df["domain"] == domain) & (df["label"] == label)]
        n = min(SAMPLES_PER_CLASS, len(group))
        selected.append(group.sample(n=n, random_state=SEED))

sample_df = pd.concat(selected, ignore_index=True)
sample_df.to_csv(OUT / "selected_images.csv", index=False)

print("Selected sample counts:")
print(sample_df.groupby(["domain", "label"]).size())

# Compute statistics on the original images.
records = []
images = {}

for _, row in sample_df.iterrows():
    path = Path(row["original_path"])
    try:
        with Image.open(path) as im:
            image = np.asarray(im.convert("L"), dtype=np.float32)

        # Normalize intensity to [0, 1] for comparable statistics.
        image = image / 255.0
        key = (row["domain"], row["label"], row["image_id"])
        images[key] = image

        records.append({
            "image_id": row["image_id"],
            "domain": row["domain"],
            "label": row["label"],
            "width": image.shape[1],
            "height": image.shape[0],
            "mean_intensity": float(image.mean()),
            "std_intensity": float(image.std()),
            "p05_intensity": float(np.percentile(image, 5)),
            "p50_intensity": float(np.percentile(image, 50)),
            "p95_intensity": float(np.percentile(image, 95)),
            "intensity_range": float(image.max() - image.min()),
        })
    except Exception as e:
        print(f"Could not read {path}: {e}")

stats = pd.DataFrame(records)
stats.to_csv(OUT / "per_image_statistics.csv", index=False)

if stats.empty:
    raise RuntimeError("No images could be read. Check the paths.")

summary = (
    stats.groupby(["domain", "label"])
    .agg(
        n=("image_id", "count"),
        mean_brightness=("mean_intensity", "mean"),
        brightness_sd=("mean_intensity", "std"),
        mean_contrast=("std_intensity", "mean"),
        contrast_sd=("std_intensity", "std"),
        mean_p05=("p05_intensity", "mean"),
        mean_p50=("p50_intensity", "mean"),
        mean_p95=("p95_intensity", "mean"),
        mean_width=("width", "mean"),
        mean_height=("height", "mean"),
    )
    .reset_index()
)

summary.to_csv(OUT / "domain_statistics_summary.csv", index=False)
print("\nSummary statistics:")
print(summary.round(4).to_string(index=False))

# Plot 1: Representative original X-rays.
fig, axes = plt.subplots(4, 5, figsize=(14, 11))
groups = [
    ("Domain1", "Normal"),
    ("Domain2", "Normal"),
    ("Domain1", "Tuberculosis"),
    ("Domain2", "Tuberculosis"),
]

for row_idx, (domain, label) in enumerate(groups):
    group_images = [
        (key, img) for key, img in images.items()
        if key[0] == domain and key[1] == label
    ][:5]

    for col_idx in range(5):
        ax = axes[row_idx, col_idx]
        ax.axis("off")
        if col_idx < len(group_images):
            key, img = group_images[col_idx]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(key[2], fontsize=7)

    axes[row_idx, 0].set_ylabel(
        f"{domain}\n{label}", fontsize=9
    )

fig.suptitle("Actual X-rays: Domain and Class Comparison")
fig.tight_layout()
fig.savefig(OUT / "01_visual_comparison.png", dpi=200)
plt.close(fig)

# Plot 2: Intensity histograms, averaged across sampled images.
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

for ax, label in zip(axes.flat, ["Normal", "Tuberculosis",
                                  "Normal", "Tuberculosis"]):
    domain = "Domain1" if ax in axes[0] else "Domain2"
    group = stats[
        (stats["domain"] == domain) & (stats["label"] == label)
    ]
    ax.hist(
        group["mean_intensity"],
        bins=12,
        alpha=0.8,
    )
    ax.set_title(f"{domain} — {label}")
    ax.set_xlabel("Per-image mean intensity")
    ax.set_ylabel("Number of images")

fig.tight_layout()
fig.savefig(OUT / "02_brightness_distributions.png", dpi=200)
plt.close(fig)

# Plot 3: Per-image contrast distributions.
fig, ax = plt.subplots(figsize=(9, 5))
plot_data = [
    stats.loc[
        (stats["domain"] == domain) & (stats["label"] == label),
        "std_intensity",
    ].dropna().to_numpy()
    for domain, label in [
        ("Domain1", "Normal"),
        ("Domain2", "Normal"),
        ("Domain1", "Tuberculosis"),
        ("Domain2", "Tuberculosis"),
    ]
]

ax.boxplot(
    plot_data,
    tick_labels=[
        "D1 Normal", "D2 Normal", "D1 TB", "D2 TB"
    ],
)
ax.set_ylabel("Per-image pixel-intensity standard deviation")
ax.set_title("Contrast Distribution by Domain and Class")
fig.tight_layout()
fig.savefig(OUT / "03_contrast_comparison.png", dpi=200)
plt.close(fig)

print("\nFinished. Results saved to:", OUT)
