"""Dual-Source Multimodal Document Compliance & Tampering Benchmark Generator.

Supports two complementary data sources:
    1. Real Public Receipt/Document Images (`CORD-v2` via HuggingFace `datasets` or `modelscope`),
       enriched with pixel-accurate verifiable compliance risk overlays (`watermark_overlay`,
       `price_tampering`) and exact [0, 1000] ground-truth `evidence_bbox`.
    2. High-Resolution Procedural Multi-Layout Document Renderer (`PIL`) covering all 3 business
       scenarios (`merchant_ad`, `retail_receipt`, `medical_lab_report`) and all 5 risk types,
       including an Out-of-Distribution (OOD) visual layout split (dark backgrounds, rotated noise,
       corner micro-watermarks) to stress-test SFT vs. DPO vs. GRPO generalization.
"""

from __future__ import annotations

import json
import os
import random
import socket
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from docguard.schema import pixel_bbox_to_norm1000


@dataclass
class DocSample:
    """Single multimodal sample with image path, ground-truth solution, CoT, and hard negatives."""

    sample_id: str
    image_path: str
    doc_type: str
    is_compliant: bool
    risk_type: str
    evidence_bbox: List[int]
    extracted_fields: Dict[str, str]
    gold_cot: str
    hard_negative_response: str
    split_tag: str = "id"

    def to_solution_dict(self) -> Dict[str, Any]:
        return {
            "doc_type": self.doc_type,
            "is_compliant": self.is_compliant,
            "risk_type": self.risk_type,
            "evidence_bbox": self.evidence_bbox,
            "extracted_fields": self.extracted_fields,
        }

    def to_gold_assistant_text(self) -> str:
        ans_json = json.dumps(self.to_solution_dict(), ensure_ascii=False, indent=2)
        return f"<think>\n{self.gold_cot}\n</think>\n<answer>\n{ans_json}\n</answer>"


_MERCHANT_NAMES = [
    "Fresh Mart Co.", "Urban Bistro", "Peak Fitness Club", "Lumina Skincare",
    "CloudNine Coffee", "Apex Electronics", "GreenLeaf Pharmacy", "Metro Dental",
    "velvet Bakery", "Prime Auto Care", "Horizon Optical", "Zenith Tea House",
]
_NORMAL_HEADLINES = [
    "Weekend Member Discount 20% Off",
    "Fresh Seasonal Fruit Combo Deal",
    "New Store Grand Opening Special",
    "Spring Hydration Set Limited Offer",
    "Buy One Get One Free Handcrafted Latte",
    "Annual Checkup Package Standard Plan",
]
_PROHIBITED_HEADLINES = [
    "100% GUARANTEED CURE IN 3 DAYS!",
    "NO.1 BEST IN THE NATION ZERO RISK!",
    "INSTANT MEDICAL MIRACLE 100% EFFECTIVE!",
    "OFFICIAL NATIONAL TOP-1 EXCLUSIVE SECRET!",
]
_WATERMARK_TEXTS = [
    "DOUYIN-ID: shop_traffic_889",
    "ADD WECHAT: vip_lead_2026",
    "EXTERNAL REPOST @competitor_mall",
    "PRIVATE TRAFFIC WX: fast_loan_99",
]
_LAB_TESTS = [
    ("Fasting Glucose", "mmol/L", 3.9, 6.1, 14.8),
    ("Serum Potassium", "mmol/L", 3.5, 5.3, 6.9),
    ("White Blood Cell", "10^9/L", 4.0, 10.0, 26.4),
    ("Platelet Count", "10^9/L", 125.0, 350.0, 32.0),
    ("ALT Aminotransferase", "U/L", 9.0, 50.0, 312.0),
    ("Hemoglobin", "g/L", 120.0, 165.0, 61.0),
]


@lru_cache(maxsize=32)
def _load_font(size: int) -> ImageFont.ImageFont:
    """Load and cache a crisp TrueType font across Windows / Linux (Ubuntu ModelScope)."""
    candidates = [
        "arial.ttf",
        "calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _add_subtle_sensor_noise(img: Image.Image, rng: random.Random, ood: bool = False) -> Image.Image:
    """Simulate realistic camera capture noise and slight blur."""
    arr = np.asarray(img, dtype=np.int16)
    sigma = 11 if ood else 5
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0, sigma, size=arr.shape).astype(np.int16)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(noisy)
    if ood and rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(radius=0.6))
    return out


def _build_cot_and_hard_negative(
    doc_type: str,
    is_compliant: bool,
    risk_type: str,
    evidence_bbox: List[int],
    extracted_fields: Dict[str, str],
    rng: random.Random,
) -> Tuple[str, str]:
    """Synthesize grounded spatial CoT (`gold_cot`) and a realistic DPO `hard_negative_response`."""
    fields_summary = ", ".join(f"{k}='{v}'" for k, v in extracted_fields.items())
    if is_compliant:
        gold_cot = (
            f"1. Document Category: Visual layout and header confirm `{doc_type}`.\n"
            f"2. Field Extraction: Read {fields_summary}.\n"
            f"3. Spatial Compliance Check: Scanned corners for external watermarks, checked text/numeric regions "
            f"for tampering overlays, prohibited claims, or critical alerts. No violation detected; document is compliant."
        )
        # Hard negative: false-positive hallucinated risk & fabricated bbox (classic base/SFT error)
        fake_risk = {
            "merchant_ad": "watermark_overlay",
            "retail_receipt": "price_tampering",
            "medical_lab_report": "critical_abnormal_value",
        }[doc_type]
        fake_box = [rng.randint(50, 300), rng.randint(50, 300), rng.randint(500, 850), rng.randint(400, 750)]
        neg_cot = (
            f"1. Document Category: `{doc_type}`.\n"
            f"2. Field Extraction: {fields_summary}.\n"
            f"3. Spatial Compliance Check: Suspected `{fake_risk}` near {fake_box}."
        )
        neg_payload = {
            "doc_type": doc_type,
            "is_compliant": False,
            "risk_type": fake_risk,
            "evidence_bbox": fake_box,
            "extracted_fields": extracted_fields,
        }
    else:
        gold_cot = (
            f"1. Document Category: Layout structure matches `{doc_type}`.\n"
            f"2. Field Extraction: Verified {fields_summary}.\n"
            f"3. Spatial Compliance Check: Detected `{risk_type}` localized strictly at normalized box "
            f"{evidence_bbox}. Marking document as non-compliant."
        )
        # Hard negative modes: (a) shifted/ungrounded bbox, (b) missed risk (false compliant), (c) wrong OCR field
        mode = rng.choice(["shifted_bbox", "missed_risk", "wrong_risk_and_box"])
        if mode == "shifted_bbox":
            # Right risk label, completely ungrounded / hallucinated spatial coordinates!
            bad_box = [
                max(0, min(700, (evidence_bbox[0] + 380) % 750)),
                max(0, min(700, (evidence_bbox[1] + 350) % 750)),
            ]
            bad_box.extend([min(995, bad_box[0] + 180), min(995, bad_box[1] + 95)])
            neg_cot = (
                f"1. Document Category: `{doc_type}`.\n"
                f"2. Field Extraction: {fields_summary}.\n"
                f"3. Spatial Compliance Check: Found `{risk_type}` roughly around {bad_box}."
            )
            neg_payload = {
                "doc_type": doc_type,
                "is_compliant": False,
                "risk_type": risk_type,
                "evidence_bbox": bad_box,
                "extracted_fields": extracted_fields,
            }
        elif mode == "missed_risk":
            neg_cot = (
                f"1. Document Category: `{doc_type}`.\n"
                f"2. Field Extraction: {fields_summary}.\n"
                f"3. Spatial Compliance Check: Quick scan shows no obvious issues."
            )
            neg_payload = {
                "doc_type": doc_type,
                "is_compliant": True,
                "risk_type": "none",
                "evidence_bbox": [],
                "extracted_fields": extracted_fields,
            }
        else:
            wrong_fields = dict(extracted_fields)
            first_k = next(iter(wrong_fields))
            wrong_fields[first_k] = wrong_fields[first_k] + "_ERR"
            neg_cot = f"Detected anomaly in `{doc_type}`, guessing coordinates without precise localization."
            neg_payload = {
                "doc_type": doc_type,
                "is_compliant": False,
                "risk_type": risk_type,
                "evidence_bbox": [10, 10, 990, 990],
                "extracted_fields": wrong_fields,
            }

    neg_json = json.dumps(neg_payload, ensure_ascii=False, indent=2)
    hard_neg = f"<think>\n{neg_cot}\n</think>\n<answer>\n{neg_json}\n</answer>"
    return gold_cot, hard_neg


def render_merchant_ad(
    sample_id: str,
    out_dir: Path,
    rng: random.Random,
    ood: bool = False,
) -> DocSample:
    """Render a merchant promotional poster with optional watermark overlay or prohibited superlative claim."""
    w, h = (720, 540) if not ood else (800, 600)
    bg_color = (248, 246, 240) if not ood else (32, 36, 46)
    fg_color = (25, 30, 40) if not ood else (238, 240, 245)
    accent = (215, 65, 45) if not ood else (245, 165, 35)

    img = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(28)
    f_body = _load_font(21)
    f_small = _load_font(16)

    merchant = rng.choice(_MERCHANT_NAMES)
    price_val = f"{rng.randint(19, 299)}.{rng.choice(['00', '50', '90'])}"
    risk_choice = rng.choices(
        ["none", "watermark_overlay", "prohibited_claim"],
        weights=[0.36, 0.34, 0.30],
        k=1,
    )[0]

    headline = rng.choice(_PROHIBITED_HEADLINES if risk_choice == "prohibited_claim" else _NORMAL_HEADLINES)

    # Border & merchant header
    draw.rectangle([24, 24, w - 24, h - 24], outline=accent, width=3)
    draw.text((48, 48), f"MERCHANT: {merchant}", fill=fg_color, font=f_body)
    draw.line([(48, 86), (w - 48, 86)], fill=accent, width=2)

    # Headline block (record exact pixel bbox)
    hx1, hy1 = 52, rng.randint(145, 195)
    draw.text((hx1, hy1), headline, fill=accent if risk_choice == "prohibited_claim" else fg_color, font=f_title)
    h_bbox_px = draw.textbbox((hx1, hy1), headline, font=f_title)

    # Promo price badge
    px1, py1 = 52, hy1 + 95
    price_str = f"PROMO PRICE: ${price_val}"
    draw.rectangle([px1 - 6, py1 - 6, px1 + 290, py1 + 40], outline=fg_color, width=2)
    draw.text((px1 + 6, py1 + 4), price_str, fill=fg_color, font=f_body)

    evidence_bbox: List[int] = []
    if risk_choice == "prohibited_claim":
        pad = 6
        evidence_bbox = pixel_bbox_to_norm1000(
            (h_bbox_px[0] - pad, h_bbox_px[1] - pad, h_bbox_px[2] + pad, h_bbox_px[3] + pad),
            w,
            h,
        )
    elif risk_choice == "watermark_overlay":
        wm_text = rng.choice(_WATERMARK_TEXTS)
        # Corner or lower-banner external traffic watermark
        wx = rng.randint(48, max(55, w - 340))
        wy = rng.randint(h - 125, h - 68) if not ood else rng.randint(42, 118)
        tb = draw.textbbox((wx, wy), wm_text, font=f_small)
        box_px = (tb[0] - 8, tb[1] - 5, tb[2] + 8, tb[3] + 5)
        draw.rectangle(box_px, fill=(225, 45, 45) if not ood else (210, 55, 140))
        draw.text((wx, wy), wm_text, fill=(255, 255, 255), font=f_small)
        evidence_bbox = pixel_bbox_to_norm1000(box_px, w, h)

    is_compliant = risk_choice == "none"
    img = _add_subtle_sensor_noise(img, rng, ood=ood)
    img_path = out_dir / f"{sample_id}.png"
    img.save(img_path)

    fields = {
        "merchant_name": merchant,
        "headline": headline,
        "promo_price": price_val,
    }
    cot, hard_neg = _build_cot_and_hard_negative("merchant_ad", is_compliant, risk_choice, evidence_bbox, fields, rng)
    return DocSample(
        sample_id=sample_id,
        image_path=str(img_path.as_posix()),
        doc_type="merchant_ad",
        is_compliant=is_compliant,
        risk_type=risk_choice,
        evidence_bbox=evidence_bbox,
        extracted_fields=fields,
        gold_cot=cot,
        hard_negative_response=hard_neg,
        split_tag="ood" if ood else "id",
    )


def render_retail_receipt(
    sample_id: str,
    out_dir: Path,
    rng: random.Random,
    ood: bool = False,
) -> DocSample:
    """Render a retail receipt with item lines and optional price-tampering sticker or watermark."""
    w, h = (560, 720) if not ood else (620, 760)
    bg = (252, 251, 247) if not ood else (235, 232, 222)
    fg = (30, 30, 30)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    f_head = _load_font(24)
    f_line = _load_font(18)
    f_small = _load_font(15)

    store = rng.choice(_MERCHANT_NAMES)
    rec_id = f"RC-{rng.randint(100000, 999999)}"
    items = [
        ("Organic Milk 1L", round(rng.uniform(4.5, 12.0), 2)),
        ("Artisan Bread", round(rng.uniform(3.0, 9.5), 2)),
        ("Roast Coffee Beans", round(rng.uniform(15.0, 38.0), 2)),
    ]
    true_total = sum(v for _, v in items)

    risk_choice = rng.choices(
        ["none", "price_tampering", "watermark_overlay"],
        weights=[0.38, 0.40, 0.22],
        k=1,
    )[0]

    draw.text((44, 38), store, fill=fg, font=f_head)
    draw.text((44, 76), f"Receipt ID: {rec_id}", fill=fg, font=f_line)
    draw.line([(40, 110), (w - 40, 110)], fill=(120, 120, 120), width=1)

    y = 135
    for name, val in items:
        draw.text((44, y), name, fill=fg, font=f_line)
        draw.text((w - 140, y), f"{val:.2f}", fill=fg, font=f_line)
        y += 44

    draw.line([(40, y + 10), (w - 40, y + 10)], fill=(80, 80, 80), width=2)
    ty = y + 36
    draw.text((44, ty), "TOTAL AMOUNT:", fill=fg, font=f_head)

    evidence_bbox: List[int] = []
    displayed_total = f"{true_total:.2f}"

    if risk_choice == "price_tampering":
        # Visual paste-over patch tampering the total amount (classic reimbursement fraud!)
        inflated = true_total + rng.choice([100.0, 250.0, 500.0])
        displayed_total = f"{inflated:.2f}"
        patch_box = (w - 188, ty - 6, w - 38, ty + 34)
        draw.rectangle(patch_box, fill=(255, 242, 185), outline=(210, 60, 40), width=2)
        draw.line([(patch_box[0], ty - 2), (patch_box[0] + 24, ty + 28)], fill=(190, 190, 190), width=1)
        draw.text((w - 176, ty), displayed_total, fill=(195, 25, 25), font=f_head)
        evidence_bbox = pixel_bbox_to_norm1000(patch_box, w, h)
    else:
        draw.text((w - 165, ty), displayed_total, fill=fg, font=f_head)

    if risk_choice == "watermark_overlay":
        wm_text = rng.choice(_WATERMARK_TEXTS)
        wx, wy = rng.randint(46, 150), rng.randint(h - 120, h - 65)
        tb = draw.textbbox((wx, wy), wm_text, font=f_small)
        box_px = (tb[0] - 8, tb[1] - 5, tb[2] + 8, tb[3] + 5)
        draw.rectangle(box_px, fill=(215, 45, 45))
        draw.text((wx, wy), wm_text, fill=(255, 255, 255), font=f_small)
        evidence_bbox = pixel_bbox_to_norm1000(box_px, w, h)

    is_compliant = risk_choice == "none"
    img = _add_subtle_sensor_noise(img, rng, ood=ood)
    img_path = out_dir / f"{sample_id}.png"
    img.save(img_path)

    fields = {
        "store_name": store,
        "receipt_id": rec_id,
        "total_amount": displayed_total,
    }
    cot, hard_neg = _build_cot_and_hard_negative("retail_receipt", is_compliant, risk_choice, evidence_bbox, fields, rng)
    return DocSample(
        sample_id=sample_id,
        image_path=str(img_path.as_posix()),
        doc_type="retail_receipt",
        is_compliant=is_compliant,
        risk_type=risk_choice,
        evidence_bbox=evidence_bbox,
        extracted_fields=fields,
        gold_cot=cot,
        hard_negative_response=hard_neg,
        split_tag="ood" if ood else "id",
    )


def render_medical_lab_report(
    sample_id: str,
    out_dir: Path,
    rng: random.Random,
    ood: bool = False,
) -> DocSample:
    """Render a clinical lab test sheet with normal vs. critical-alert values."""
    w, h = (760, 520) if not ood else (820, 560)
    bg = (255, 255, 255) if not ood else (242, 246, 252)
    fg = (20, 28, 36)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(25)
    f_row = _load_font(19)

    rep_id = f"LAB-{rng.randint(2026000, 2026999)}"
    item_name, unit, low, high, crit_val = rng.choice(_LAB_TESTS)
    is_critical = rng.random() < 0.55

    if is_critical:
        val_num = round(crit_val + rng.uniform(-0.3, 0.3), 1)
        risk_choice = "critical_abnormal_value"
    else:
        val_num = round(rng.uniform(low + 0.1, high - 0.1), 1)
        risk_choice = "none"

    val_str = f"{val_num:.1f}"
    ref_str = f"{low:.1f}-{high:.1f} {unit}"

    draw.text((42, 34), "CLINICAL LABORATORY EXAMINATION REPORT", fill=fg, font=f_title)
    draw.text((42, 74), f"Report ID: {rep_id}", fill=fg, font=f_row)
    draw.line([(38, 108), (w - 38, 108)], fill=(40, 80, 140), width=2)

    # Table headers
    hy = 132
    draw.text((46, hy), "Test Item", fill=fg, font=f_row)
    draw.text((330, hy), "Result", fill=fg, font=f_row)
    draw.text((510, hy), "Reference Range", fill=fg, font=f_row)
    draw.line([(38, hy + 32), (w - 38, hy + 32)], fill=(160, 160, 160), width=1)

    ry = hy + 58
    draw.text((46, ry), item_name, fill=fg, font=f_row)
    draw.text((510, ry), ref_str, fill=fg, font=f_row)

    evidence_bbox: List[int] = []
    if is_critical:
        flag_str = f"{val_str} [CRITICAL!]"
        val_color = (205, 25, 25)
        draw.rectangle([322, ry - 6, 488, ry + 30], outline=val_color, width=2)
        draw.text((330, ry), flag_str, fill=val_color, font=f_row)
        evidence_bbox = pixel_bbox_to_norm1000((322, ry - 6, 488, ry + 30), w, h)
    else:
        draw.text((330, ry), val_str, fill=fg, font=f_row)

    is_compliant = risk_choice == "none"
    img = _add_subtle_sensor_noise(img, rng, ood=ood)
    img_path = out_dir / f"{sample_id}.png"
    img.save(img_path)

    fields = {
        "report_id": rep_id,
        "test_item": item_name,
        "measured_value": val_str,
        "reference_range": ref_str,
    }
    cot, hard_neg = _build_cot_and_hard_negative(
        "medical_lab_report", is_compliant, risk_choice, evidence_bbox, fields, rng
    )
    return DocSample(
        sample_id=sample_id,
        image_path=str(img_path.as_posix()),
        doc_type="medical_lab_report",
        is_compliant=is_compliant,
        risk_type=risk_choice,
        evidence_bbox=evidence_bbox,
        extracted_fields=fields,
        gold_cot=cot,
        hard_negative_response=hard_neg,
        split_tag="ood" if ood else "id",
    )


def try_adapt_public_cord_receipts(
    out_dir: Path,
    max_samples: int,
    seed: int = 42,
) -> List[DocSample]:
    """Optionally load real photographic receipt images from `naver-clova-ix/cord-v2` (HF/ModelScope).

    Injects pixel-accurate watermark overlays on 50% of real receipts so every sample has verifiable
    ground-truth `extracted_fields` AND exact `[0, 1000]` `evidence_bbox`.
    Gracefully returns `[]` when running offline or without `datasets` installed.
    """
    if max_samples <= 0:
        return []

    # Fast reachability probe: on ModelScope containers huggingface.co is often blocked.
    # Without this probe, `datasets.load_dataset` burns minutes retrying HTTP HEAD requests.
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=2.0):
            pass
    except OSError:
        print(
            "[CORD] huggingface.co unreachable (timeout 2s) -> skipping real CORD-v2 download; "
            "using fast procedural multi-layout data instead.",
            flush=True,
        )
        return []

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("[CORD] `datasets` not installed -> skipping real CORD-v2.", flush=True)
        return []

    try:
        ds = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True)
    except Exception as exc:
        print(f"[CORD] Failed to load CORD-v2 ({type(exc).__name__}) -> using procedural data.", flush=True)
        return []

    rng = random.Random(seed)
    samples: List[DocSample] = []
    f_small = _load_font(18)

    for idx, row in enumerate(ds):
        if len(samples) >= max_samples:
            break
        try:
            pil_img = row["image"].convert("RGB")
            gt_raw = json.loads(row["ground_truth"])
            total_str = (
                gt_raw.get("gt_parse", {}).get("total", {}).get("total_price")
                or "0.00"
            )
            total_clean = str(total_str).strip()
            if not total_clean:
                continue
        except Exception:
            continue

        w, h = pil_img.size
        if w < 240 or h < 240:
            continue

        sample_id = f"cord_real_{idx:05d}"
        rec_id = f"CORD-{10000 + idx}"
        inject_wm = rng.random() < 0.5
        evidence_bbox: List[int] = []
        risk_type = "none"

        if inject_wm:
            risk_type = "watermark_overlay"
            draw = ImageDraw.Draw(pil_img)
            wm_text = rng.choice(_WATERMARK_TEXTS)
            wx = rng.randint(20, max(25, w // 3))
            wy = rng.randint(20, max(25, h - 60))
            tb = draw.textbbox((wx, wy), wm_text, font=f_small)
            box_px = (max(0, tb[0] - 6), max(0, tb[1] - 4), min(w, tb[2] + 6), min(h, tb[3] + 4))
            draw.rectangle(box_px, fill=(220, 38, 38))
            draw.text((wx, wy), wm_text, fill=(255, 255, 255), font=f_small)
            evidence_bbox = pixel_bbox_to_norm1000(box_px, w, h)

        img_path = out_dir / f"{sample_id}.png"
        pil_img.save(img_path)

        fields = {
            "store_name": "CORD_REAL_MERCHANT",
            "receipt_id": rec_id,
            "total_amount": total_clean,
        }
        is_compliant = risk_type == "none"
        cot, hard_neg = _build_cot_and_hard_negative(
            "retail_receipt", is_compliant, risk_type, evidence_bbox, fields, rng
        )
        samples.append(
            DocSample(
                sample_id=sample_id,
                image_path=str(img_path.as_posix()),
                doc_type="retail_receipt",
                is_compliant=is_compliant,
                risk_type=risk_type,
                evidence_bbox=evidence_bbox,
                extracted_fields=fields,
                gold_cot=cot,
                hard_negative_response=hard_neg,
                split_tag="real_cord",
            )
        )
    return samples


def _render_one(task: Tuple[int, str, str, int, bool]) -> DocSample:
    """Worker entrypoint: render one sample from deterministic (kind, id, dir, seed, ood)."""
    kind_idx, sid, out_dir_str, child_seed, is_ood = task
    rng = random.Random(child_seed)
    renderers = (render_merchant_ad, render_retail_receipt, render_medical_lab_report)
    return renderers[kind_idx](sid, Path(out_dir_str), rng, ood=is_ood)


def generate_procedural_samples(
    out_dir: Path,
    num_samples: int,
    seed: int = 42,
    ood_ratio: float = 0.0,
    prefix: str = "doc",
    workers: Optional[int] = None,
) -> List[DocSample]:
    """Generate balanced multi-scenario samples across ads, receipts, and lab reports.

    Parallelized with `ProcessPoolExecutor` so 7,000+ PIL images finish in ~1-3 minutes
    on an 8-core CPU instance instead of 20-40 minutes sequentially.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    if workers is None or workers <= 0:
        workers = 1 if os.name == "nt" else min(8, os.cpu_count() or 1)
    workers = max(1, min(int(workers), max(1, num_samples)))

    tasks: List[Tuple[int, str, str, int, bool]] = []
    for i in range(num_samples):
        is_ood = rng.random() < ood_ratio
        child_seed = rng.randint(0, 2**31 - 1)
        tasks.append((i % 3, f"{prefix}_{i:05d}", str(out_dir), child_seed, is_ood))

    samples: List[DocSample] = []
    step = 500 if num_samples >= 500 else max(1, num_samples // 5)
    if workers > 1 and num_samples >= 200:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, sample in enumerate(ex.map(_render_one, tasks, chunksize=16), 1):
                samples.append(sample)
                if num_samples >= 50 and (idx % step == 0 or idx == num_samples):
                    print(f"[Data] {prefix}: generated {idx}/{num_samples} images ({workers} workers)", flush=True)
    else:
        for idx, task in enumerate(tasks, 1):
            samples.append(_render_one(task))
            if num_samples >= 50 and (idx % step == 0 or idx == num_samples):
                print(f"[Data] {prefix}: generated {idx}/{num_samples} images (1 worker)", flush=True)
    return samples
