
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================
ROOT = Path(r"C:\projects")

DOMAIN1 = ROOT / "Final Year Project" / "Dataset" / "Domain 1-NLM"
DOMAIN2 = ROOT / "Final Year Project" / "Dataset" / "Domain 2-Mendeley"

OUTPUT_DIR = ROOT / "Techarch1" / "outputs" / "mentor_evidence_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_PER_CLASS = 100
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

random.seed(SEED)
np.random.seed(SEED)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.titlesize": 14
})


# ============================================================
# HELPERS
# ============================================================
def find_class_folder(domain_path, class_name):
    """Find a class folder case-insensitively."""
    if not domain_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {domain_path}")

    candidates = [
        p for p in domain_path.iterdir()
        if p.is_dir() and p.name.lower() == class_name.lower()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Class '{class_name}' not found under {domain_path}"
        )

    return candidates[0]


def image_files(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_domain_images(domain_path, class_name):
    folder = find_class_folder(domain_path, class_name)
    return image_files(folder)


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def sample_files(files, n=1):
    if len(files) == 0:
        raise ValueError("No images found to sample.")

    return random.sample(files, min(n, len(files)))


def save_figure(fig, filename):
    output_path = OUTPUT_DIR / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", output_path)


def get_domain_class_data(domain_path):
    return {
        "Normal": get_domain_images(domain_path, "Normal"),
        "Tuberculosis": get_domain_images(domain_path, "Tuberculosis")
    }


# Load datasets and verify paths
domain1_data = get_domain_class_data(DOMAIN1)
domain2_data = get_domain_class_data(DOMAIN2)

print("\nDATASET COUNTS")
for domain_name, data in [
    ("Domain 1 - NLM", domain1_data),
    ("Domain 2 - Mendeley", domain2_data)
]:
    print(domain_name)
    for class_name, files in data.items():
        print(f"  {class_name}: {len(files)} images")


# ============================================================
# FIGURE 1: REPRESENTATIVE CHEST X-RAYS
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(9, 9))

selections = [
    ("Domain 1 - NLM", domain1_data),
    ("Domain 2 - Mendeley", domain2_data)
]

for col, (domain_name, data) in enumerate(selections):
    normal_image = sample_files(data["Normal"])[0]
    tb_image = sample_files(data["Tuberculosis"])[0]

    axes[0, col].imshow(load_gray(normal_image), cmap="gray")
    axes[0, col].set_title(f"{domain_name}: Normal")

    axes[1, col].imshow(load_gray(tb_image), cmap="gray")
    axes[1, col].set_title(f"{domain_name}: Tuberculosis")

for ax in axes.ravel():
    ax.axis("off")

fig.suptitle("Figure 1. Representative Chest X-ray Images Across Domains")
fig.tight_layout()
save_figure(fig, "figure1_representative_domain_images.png")


# ============================================================
# FIGURE 3: GRAYSCALE INTENSITY HISTOGRAMS
# Sample images from each domain and class.
# Each image is normalized to [0, 1] for comparison.
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

domain_items = [
    ("Domain 1 - NLM", domain1_data),
    ("Domain 2 - Mendeley", domain2_data)
]

for ax, (domain_name, data) in zip(axes, domain_items):
    for class_name in ["Normal", "Tuberculosis"]:
        files = data[class_name]
        chosen = sample_files(files, SAMPLE_PER_CLASS)

        pixel_values = []
        for path in chosen:
            pixels = load_gray(path).astype(np.float32) / 255.0
            pixel_values.append(pixels.ravel())

        values = np.concatenate(pixel_values)

        ax.hist(
            values,
            bins=50,
            range=(0, 1),
            density=True,
            histtype="step",
            linewidth=1.8,
            label=f"{class_name} (n={len(chosen)} images)"
        )

    ax.set_title(domain_name)
    ax.set_xlabel("Normalized grayscale intensity")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle("Figure 3. Grayscale Intensity Distributions Across Domains")
fig.tight_layout()
save_figure(fig, "figure3_intensity_histograms.png")


# ============================================================
# FIGURE 4: TBX11K CLUSTER -1 AND CLUSTER 0
# Locate representative images using existing cluster metadata.
# ============================================================
OUTPUT_ROOT = ROOT / "Techarch1" / "outputs"

cluster_csv_candidates = list(
    OUTPUT_ROOT.rglob("metadata_cluster_join.csv")
)

cluster_csv = None
for candidate in cluster_csv_candidates:
    try:
        preview = pd.read_csv(candidate, nrows=5)
        columns_lower = {c.lower() for c in preview.columns}

        if any("cluster" in c for c in columns_lower):
            cluster_csv = candidate
            break
    except Exception:
        continue

if cluster_csv is None:
    print(
        "\nWARNING: metadata_cluster_join.csv not found. "
        "Skipping Figure 4."
    )
else:
    print("\nCluster metadata:", cluster_csv)
    metadata = pd.read_csv(cluster_csv)

    print("Metadata columns:", metadata.columns.tolist())

    cluster_col = next(
        (c for c in metadata.columns if "cluster" in c.lower()),
        None
    )

    path_col = next(
        (
            c for c in metadata.columns
            if any(term in c.lower() for term in [
                "image_path", "filepath", "file_path",
                "image_file", "file", "path"
            ])
        ),
        None
    )

    if cluster_col is None or path_col is None:
        print(
            "WARNING: Could not identify cluster and image-path "
            "columns automatically. Figure 4 was skipped."
        )
    else:
        def resolve_image_path(value):
            p = Path(str(value))

            if p.is_file():
                return p

            # Try relative to metadata folder and project root
            for base in [cluster_csv.parent, ROOT]:
                candidate = base / p
                if candidate.is_file():
                    return candidate

            # Fallback: match by filename
            filename = p.name
            if filename:
                matches = list(ROOT.rglob(filename))
                matches = [
                    m for m in matches
                    if m.is_file()
                    and not any(
                        part.lower() in {
                            ".venv", "venv", ".git", "node_modules"
                        }
                        for part in m.parts
                    )
                ]
                if matches:
                    return matches[0]

            return None

        cluster_images = {}

        for cluster_id in [-1, 0]:
            rows = metadata[
                pd.to_numeric(
                    metadata[cluster_col], errors="coerce"
                ) == cluster_id
            ]

            resolved = []
            for _, row in rows.iterrows():
                image_path = resolve_image_path(row[path_col])
                if image_path is not None:
                    resolved.append(image_path)

            # Deduplicate paths
            resolved = list(dict.fromkeys(resolved))
            cluster_images[cluster_id] = resolved

            print(
                f"Cluster {cluster_id}: "
                f"{len(rows)} metadata rows, "
                f"{len(resolved)} resolved images"
            )

        if all(cluster_images[c] for c in [-1, 0]):
            fig, axes = plt.subplots(2, 4, figsize=(12, 6))

            for row_index, cluster_id in enumerate([-1, 0]):
                chosen = sample_files(
                    cluster_images[cluster_id], n=4
                )

                for col_index, path in enumerate(chosen):
                    axes[row_index, col_index].imshow(
                        load_gray(path), cmap="gray"
                    )
                    axes[row_index, col_index].set_title(
                        f"Cluster {cluster_id}"
                    )
                    axes[row_index, col_index].axis("off")

            fig.suptitle(
                "Figure 4. Representative TBX11K Appearance Clusters"
            )
            fig.tight_layout()
            save_figure(
                fig, "figure4_tbx11k_appearance_clusters.png"
            )
        else:
            print(
                "WARNING: Could not resolve images for both clusters. "
                "Check the metadata image-path column."
            )


# ============================================================
# FIGURE 5: CLASS DISTRIBUTION ACROSS DOMAINS
# Uses actual image counts from the dataset folders.
# ============================================================
domains = ["Domain 1 - NLM", "Domain 2 - Mendeley"]
normal_counts = [
    len(domain1_data["Normal"]),
    len(domain2_data["Normal"])
]
tb_counts = [
    len(domain1_data["Tuberculosis"]),
    len(domain2_data["Tuberculosis"])
]

x = np.arange(len(domains))
width = 0.34

fig, ax = plt.subplots(figsize=(8, 5))

bars_normal = ax.bar(
    x - width / 2,
    normal_counts,
    width,
    label="Normal"
)
bars_tb = ax.bar(
    x + width / 2,
    tb_counts,
    width,
    label="Tuberculosis"
)

ax.bar_label(bars_normal, padding=3)
ax.bar_label(bars_tb, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(domains)
ax.set_ylabel("Number of images")
ax.set_title("Figure 5. Class Distribution Across Domains")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save_figure(fig, "figure5_class_distribution.png")


# ============================================================
# SAVE COUNTS FOR REPORTING
# ============================================================
counts_df = pd.DataFrame({
    "Domain": domains,
    "Normal": normal_counts,
    "Tuberculosis": tb_counts
})
counts_df["Total"] = counts_df["Normal"] + counts_df["Tuberculosis"]
counts_df["Normal_percent"] = (
    100 * counts_df["Normal"] / counts_df["Total"]
)
counts_df["Tuberculosis_percent"] = (
    100 * counts_df["Tuberculosis"] / counts_df["Total"]
)

counts_df.to_csv(
    OUTPUT_DIR / "class_distribution_counts.csv",
    index=False
)

print("\nClass distribution:")
print(counts_df.to_string(index=False))

print("\nFinished. Output directory:")
print(OUTPUT_DIR)
