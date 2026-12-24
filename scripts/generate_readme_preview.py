"""Generate a 3-panel visual showcase of VLM-DocGuard tasks (`assets/benchmark_samples_preview.png`)."""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from docguard.data.synthetic_bench import (
    render_medical_lab_report,
    render_merchant_ad,
    render_retail_receipt,
)


def build_preview(out_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        # Pick seeds that deterministically showcase 3 distinct non-compliant visual violations
        ad_sample = None
        for s in range(1, 50):
            cand = render_merchant_ad("ad", tdir, random.Random(s), ood=False)
            if cand.risk_type == "watermark_overlay":
                ad_sample = cand
                break

        rec_sample = None
        for s in range(1, 50):
            cand = render_retail_receipt("rec", tdir, random.Random(s), ood=False)
            if cand.risk_type == "price_tampering":
                rec_sample = cand
                break

        lab_sample = None
        for s in range(1, 50):
            cand = render_medical_lab_report("lab", tdir, random.Random(s), ood=False)
            if cand.risk_type == "critical_abnormal_value":
                lab_sample = cand
                break

        samples = [
            ("(a) Merchant Ad: External Watermark Recall", ad_sample),
            ("(b) Retail Receipt: Price Tampering Audit", rec_sample),
            ("(c) Medical Lab Sheet: Critical Value Grounding", lab_sample),
        ]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        for ax, (title, smp) in zip(axes, samples):
            assert smp is not None
            img = Image.open(smp.image_path)
            w, h = img.size
            ax.imshow(img)
            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            ax.axis("off")

            if smp.evidence_bbox:
                nx1, ny1, nx2, ny2 = smp.evidence_bbox
                x1, y1 = nx1 / 1000.0 * w, ny1 / 1000.0 * h
                bw, bh = (nx2 - nx1) / 1000.0 * w, (ny2 - ny1) / 1000.0 * h
                rect = patches.Rectangle(
                    (x1, y1),
                    bw,
                    bh,
                    linewidth=2.4,
                    edgecolor="#e63946",
                    facecolor="none",
                    linestyle="--",
                )
                ax.add_patch(rect)
                label_y = y1 - 8 if y1 > 55 else y1 + bh + 18
                label_x = max(12.0, min(x1, w * 0.16))
                ax.text(
                    label_x,
                    label_y,
                    f"GT {smp.risk_type}: {smp.evidence_bbox}",
                    color="white",
                    fontsize=8.0,
                    fontweight="bold",
                    bbox={"facecolor": "#d62828", "alpha": 0.90, "pad": 2.5, "edgecolor": "none"},
                )

        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "assets" / "benchmark_samples_preview.png"
    build_preview(target)
    print(f"Saved preview to {target}")
