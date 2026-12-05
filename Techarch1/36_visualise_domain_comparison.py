
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "outputs" / "01_metadata" / "dual_view_splits.csv"
OUTPUT_DIR = ROOT / "outputs" / "19_domain_visual_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

# Inspect test images from both domains.
df = df[
    (df["split"] == "test")
    & (df["views_valid"].astype(str).str.lower() == "true")
].copy()

# Select Normal and TB examples from each domain.
# Start with 4 images per domain/class.
for domain in ["Domain1", "Domain2"]:
    for label in ["Normal", "Tuberculosis"]:
        subset = df[
            (df["domain"] == domain)
            & (df["label"] == label)
        ].head(4)

        if subset.empty:
            print(f"No samples for {domain}, {label}")
            continue

        fig, axes = plt.subplots(
            len(subset), 2, figsize=(8, 3 * len(subset))
        )

        if len(subset) == 1:
            axes = [axes]

        for row_axes, (_, row) in zip(axes, subset.iterrows()):
            with Image.open(row["original_view"]) as img:
                original = img.convert("L").copy()

            with Image.open(row["lung_view"]) as img:
                lung = img.convert("L").copy()

            row_axes[0].imshow(original, cmap="gray")
            row_axes[0].set_title(
                f"Original | {row['image_id']}"
            )
            row_axes[0].axis("off")

            row_axes[1].imshow(lung, cmap="gray")
            row_axes[1].set_title("Lung-masked")
            row_axes[1].axis("off")

        fig.suptitle(f"{domain} — {label}", fontsize=14)
        fig.tight_layout()

        filename = f"{domain}_{label.lower()}_comparison.png"
        output_path = OUTPUT_DIR / filename
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

        print("Saved:", output_path)

print("\nVisual inspection images saved in:", OUTPUT_DIR)
