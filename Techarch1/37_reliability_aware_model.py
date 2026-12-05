
import torch
import torch.nn as nn

from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path


ROOT = Path(__file__).resolve().parent

spec = spec_from_file_location(
    "shared_resnet18",
    ROOT / "13_shared_resnet18.py",
)
module = module_from_spec(spec)
spec.loader.exec_module(module)

SharedResNet18 = module.SharedResNet18


class ReliabilityAwareDualViewModel(nn.Module):
    """
    Experimental reliability-aware dual-view classifier.

    Original X-ray ─┐
                   ├─ Shared ResNet-18 ─┐
    Lung view ─────┘                    │
                                        ▼
                             Feature-dependent gate
                                        │
                                        ▼
                              Weighted feature fusion
                                        │
                                        ▼
                                TB classifier

    The gate learns a per-feature weighting between the two views.
    It is a learned feature gate, not a verified measure of clinical
    or segmentation reliability.
    """

    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()

        self.backbone = SharedResNet18(pretrained=pretrained)

        self.feature_dim = 512

        # Learns a separate gate value for each feature dimension.
        self.gate = nn.Sequential(
            nn.Linear(1024, 512),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, original, lung):
        original_features, lung_features = self.backbone(
            original,
            lung,
        )

        combined = torch.cat(
            [original_features, lung_features],
            dim=1,
        )

        gate_weights = self.gate(combined)

        fused_features = (
            gate_weights * original_features
            + (1.0 - gate_weights) * lung_features
        )

        logits = self.classifier(fused_features)

        return {
            "logits": logits,
            "original_features": original_features,
            "lung_features": lung_features,
            "gate_weights": gate_weights,
            "fused_features": fused_features,
        }


if __name__ == "__main__":
    model = ReliabilityAwareDualViewModel(
        pretrained=False
    )
    model.eval()

    original = torch.randn(2, 1, 224, 224)
    lung = torch.randn(2, 1, 224, 224)

    with torch.no_grad():
        output = model(original, lung)

    assert output["logits"].shape == (2, 1)
    assert output["gate_weights"].shape == (2, 512)
    assert output["fused_features"].shape == (2, 512)

    assert torch.all(output["gate_weights"] >= 0)
    assert torch.all(output["gate_weights"] <= 1)

    print("Reliability-aware model verification passed.")
    print("Logits:", tuple(output["logits"].shape))
    print("Gate:", tuple(output["gate_weights"].shape))
    print("Fused features:", tuple(output["fused_features"].shape))
