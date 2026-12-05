
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------
DATASET = Path(
    r"C:\Users\nithy\Downloads\archive (3)\tbx11k-simplified"
)
CLUSTER_FILE = Path(
    r"C:\Users\nithy\Downloads\appearance_clusters.csv"
)
OUT = Path("outputs/22_tbx11k_cluster_analysis")
OUT.mkdir(parents=True, exist_ok=True)

IMAGE_DIRS = [
    DATASET / "images",
    DATASET / "test",
]

# --------------------------------------------------
# 2. LOAD FILES
# --------------------------------------------------
clusters = pd.read_csv(CLUSTER_FILE)
metadata = pd.read_csv(DATASET / "data.csv")

clusters["fname"] = clusters["path"].apply(
    lambda x: Path(str(x).replace("\\", "/")).name
)

# Inspect duplicate filenames before merging.
print("Cluster records:", len(clusters))
print("Unique cluster filenames:", clusters["fname"].nunique())
print("\nCluster counts:")
print(clusters["appearance_cluster"].value_counts(dropna=False))

# If a filename appears in multiple clusters, do not
# silently assign it to an arbitrary cluster.
conflicts = (
    clusters.groupby("fname")["appearance_cluster"]
    .nunique()
)
conflicting_names = conflicts[conflicts > 1].index

clusters_clean = clusters[
    ~clusters["fname"].isin(conflicting_names)
].drop_duplicates("fname")

metadata = metadata.drop_duplicates("fname")

merged = metadata.merge(
    clusters_clean[["fname", "appearance_cluster"]],
    on="fname",
    how="inner",
    validate="one_to_one",
)

# Find the actual local image paths.
image_lookup = {}
for folder in IMAGE_DIRS:
    if folder.exists():
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp"
            }:
                image_lookup.setdefault(p.name, p)

merged["local_path"] = merged["fname"].map(image_lookup)
matched = merged[merged["local_path"].notna()].copy()

print("\nMetadata records:", len(metadata))
print("Cluster filenames matching metadata:", len(merged))
print("Records with local images:", len(matched))
print("Missing local images:", len(merged) - len(matched))
print("Conflicting filenames excluded:", len(conflicting_names))

merged.to_csv(OUT / "metadata_cluster_join.csv", index=False)

if matched.empty:
    raise RuntimeError(
        "No images matched. Check the image paths and filenames."
    )

# --------------------------------------------------
# 3. IMAGE MEASUREMENTS
# --------------------------------------------------
def measure_image(path):
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            width, height = im.size

            # Downsample large images consistently for
            # computationally comparable measurements.
            im.thumbnail((512, 512))
            arr = np.asarray(im, dtype=np.float32) / 255.0

            # Brightness and contrast
            brightness = float(arr.mean())
            contrast = float(arr.std())
            p05, p50, p95 = np.percentile(
                arr, [5, 50, 95]
            )

            # Edge strength: descriptive sharpness proxy
            edges = np.asarray(
                im.filter(ImageFilter.FIND_EDGES),
                dtype=np.float32
            ) / 255.0
            edge_strength = float(edges.std())

            # High-pass residual: rough texture/noise proxy.
            # This is not a pure sensor-noise measurement.
            blurred = np.asarray(
                im.filter(ImageFilter.GaussianBlur(radius=1)),
                dtype=np.float32
            ) / 255.0
            residual = arr - blurred
            highpass_std = float(residual.std())

            # Dark pixels near the image perimeter
            h, w = arr.shape
            band = max(1, int(min(h, w) * 0.05))
            border = np.concatenate([
                arr[:band, :].ravel(),
                arr[-band:, :].ravel(),
                arr[:, :band].ravel(),
                arr[:, -band:].ravel(),
            ])
            dark_border_fraction = float((border < 0.05).mean())

            return {
                "width": width,
                "height": height,
                "brightness": brightness,
                "contrast": contrast,
                "p05": float(p05),
                "median": float(p50),
                "p95": float(p95),
                "edge_strength": edge_strength,
                "highpass_std": highpass_std,
                "dark_border_fraction": dark_border_fraction,
                "aspect_ratio": width / height if height else np.nan,
                "error": "",
            }
    except Exception as exc:
        return {"error": str(exc)}


rows = []
for i, row in enumerate(matched.itertuples(index=False), 1):
    result = measure_image(Path(row.local_path))
    result.update({
        "fname": row.fname,
        "appearance_cluster": row.appearance_cluster,
        "target": getattr(row, "target", None),
        "tb_type": getattr(row, "tb_type", None),
        "image_type": getattr(row, "image_type", None),
        "source": getattr(row, "source", None),
        "local_path": row.local_path,
    })
    rows.append(result)

    if i % 500 == 0:
        print(f"Measured {i}/{len(matched)} images")

stats = pd.DataFrame(rows)
stats.to_csv(OUT / "per_image_measurements.csv", index=False)

valid = stats[stats["error"].fillna("") == ""].copy()
if valid.empty:
    raise RuntimeError("No images were successfully measured.")

# --------------------------------------------------
# 4. SUMMARIES
# --------------------------------------------------
metrics = [
    "brightness", "contrast", "p05", "median", "p95",
    "edge_strength", "highpass_std",
    "dark_border_fraction", "width", "height",
    "aspect_ratio",
]

summary = (
    valid.groupby("appearance_cluster")[metrics]
    .agg(["count", "mean", "std", "median"])
)
summary.to_csv(OUT / "cluster_measurement_summary.csv")

print("\nIMAGE MEASUREMENT SUMMARY:")
print(
    valid.groupby("appearance_cluster")[metrics]
    .mean()
    .round(4)
    .to_string()
)

# Compare cluster composition with metadata categories.
for col in ["target", "tb_type", "image_type", "source"]:
    if col in valid.columns:
        table = pd.crosstab(
            valid["appearance_cluster"],
            valid[col],
            normalize="index"
        ).round(4)
        table.to_csv(OUT / f"cluster_composition_{col}.csv")
        print(f"\n{col.upper()} proportions by cluster:")
        print(table.to_string())

# Class-wise comparisons reduce confounding by label.
for col in ["target", "image_type"]:
    if col in valid.columns:
        table = (
            valid.groupby(["appearance_cluster", col])[metrics]
            .mean()
            .round(4)
        )
        table.to_csv(OUT / f"classwise_measurements_{col}.csv")

# --------------------------------------------------
# 5. PLOTS
# --------------------------------------------------
cluster_order = sorted(valid["appearance_cluster"].dropna().unique())

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
plot_metrics = [
    ("brightness", "Mean brightness"),
    ("contrast", "Pixel contrast (standard deviation)"),
    ("edge_strength", "Edge-strength proxy"),
    ("highpass_std", "High-pass residual (texture/noise proxy)"),
]

for ax, (metric, title) in zip(axes.ravel(), plot_metrics):
    data = [
        valid.loc[
            valid["appearance_cluster"] == c, metric
        ].dropna().values
        for c in cluster_order
    ]
    ax.boxplot(data, tick_labels=[str(c) for c in cluster_order])
    ax.set_title(title)
    ax.set_xlabel("Appearance cluster")
    ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "01_cluster_image_quality.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, metric, title in [
    (axes[0], "dark_border_fraction", "Dark border fraction"),
    (axes[1], "aspect_ratio", "Aspect ratio"),
]:
    data = [
        valid.loc[
            valid["appearance_cluster"] == c, metric
        ].dropna().values
        for c in cluster_order
    ]
    ax.boxplot(data, tick_labels=[str(c) for c in cluster_order])
    ax.set_title(title)
    ax.set_xlabel("Appearance cluster")
    ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "02_cluster_framing.png", dpi=180)
plt.close(fig)

# Representative image grid for visual inspection
rng = np.random.default_rng(42)
ncols = 5
nrows = len(cluster_order) * 2
fig, axes = plt.subplots(
    nrows, ncols, figsize=(13, 3 * nrows)
)
axes = np.atleast_2d(axes)

for group_idx, c in enumerate(cluster_order):
    subset = valid[valid["appearance_cluster"] == c]
    count = min(ncols, len(subset))
    if count:
        picks = rng.choice(subset.index, size=count, replace=False)
        for j, idx in enumerate(picks):
            with Image.open(valid.loc[idx, "local_path"]) as im:
                axes[group_idx * 2, j].imshow(
                    im.convert("L"), cmap="gray"
                )
                axes[group_idx * 2, j].axis("off")
        axes[group_idx * 2, 0].set_ylabel(
            f"Cluster {c}", fontsize=11
        )

    # Second row: same cluster, additional random examples
    if len(subset) > count:
        remaining = subset.drop(index=picks if count else [])
        count2 = min(ncols, len(remaining))
        if count2:
            picks2 = rng.choice(
                remaining.index, size=count2, replace=False
            )
            for j, idx in enumerate(picks2):
                with Image.open(valid.loc[idx, "local_path"]) as im:
                    axes[group_idx * 2 + 1, j].imshow(
                        im.convert("L"), cmap="gray"
                    )
                    axes[group_idx * 2 + 1, j].axis("off")

for ax in axes.ravel():
    if not ax.has_data():
        ax.axis("off")

fig.tight_layout()
fig.savefig(OUT / "03_representative_images.png", dpi=160)
plt.close(fig)

print("\nAnalysis complete.")
print("Results saved to:", OUT.resolve())
print("Successful image measurements:", len(valid))
print("Measurement errors:", (stats["error"].fillna("") != "").sum())
