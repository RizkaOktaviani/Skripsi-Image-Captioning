# -*- coding: utf-8 -*-
"""
Evaluasi BLIP-2 QLoRA (caption Bahasa Indonesia) terhadap ground-truth ID.

- GT ID      : data/labels/test_gt_id_bilingual.json
- Pred QLoRA : data/labels/captions_id_test_qlora_raw.jsonl

Metrik yang dihitung:
- METEOR
- CIDEr
- BERTScore (lang='id')
- SPICE

Output: outputs/metrics_qlora_id.xlsx
"""

import json
from pathlib import Path
from typing import List, Tuple

import torch
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from bert_score import score as bert_score
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice
from openpyxl import Workbook

# ============================================================
# KONFIGURASI
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BERT_DEVICE = DEVICE
print("Device BERT dipakai:", BERT_DEVICE)

BASE_DIR = Path(__file__).resolve().parent.parent

IMG_DIR = BASE_DIR / "data" / "cleaned_images"

# ground truth ID
LABEL_ID_PATH = BASE_DIR / "data" / "labels" / "test_gt_id_bilingual.json"

# prediksi QLoRA (RAW, bukan yang clean)
PRED_QLORA_PATH = BASE_DIR / "data" / "labels" / "captions_id_test_qlora_clean.jsonl"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXCEL_PATH = OUTPUT_DIR / "metrics_qlora_id.xlsx"


# ============================================================
# FUNGSI BACA LABEL GT
# ============================================================
def load_gt_id(path: Path):
    """
    Baca ground-truth ID, output list dict:
    {"image": "xxx.jpg", "caption": "..."}

    Struktur file fleksibel: "image"/"image_id"/"file_name" + "caption"/"text"/"sentence"
    """
    if not path.is_file():
        raise FileNotFoundError(f"Label file tidak ditemukan: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    entries = []
    for item in data:
        img_name = item.get("image") or item.get("image_id") or item.get("file_name")
        cap = item.get("caption") or item.get("text") or item.get("sentence")
        if img_name is None or cap is None:
            continue

        # normalisasi nama file (pastikan memang ada di folder cleaned_images)
        img_path = IMG_DIR / img_name
        if img_path.is_file():
            entries.append({"image": img_path.name, "caption": cap})
            continue

        # coba cari pakai stem beda ext
        stem = Path(img_name).stem
        found = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
            cand = IMG_DIR / f"{stem}{ext}"
            if cand.is_file():
                found = cand.name
                break

        if found:
            entries.append({"image": found, "caption": cap})

    print(f"✓ GT ID: {len(entries)} pasangan gambar-caption valid.")
    return entries


# ============================================================
# FUNGSI BACA PREDIKSI QLORA
# ============================================================
def load_qlora_preds(path: Path):
    """
    Baca file JSONL QLoRA:
    {"image_path": "data/cleaned_images/xxx.jpg", "caption_id_qlora": "..."}

    Output: dict { "xxx.jpg": "caption ..." }
    """
    if not path.is_file():
        raise FileNotFoundError(f"Prediksi QLoRA tidak ditemukan: {path}")

    preds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        img_path = obj.get("image_path")
        cap = obj.get("caption_id_qlora")
        if not img_path or cap is None:
            continue

        # ambil hanya nama file-nya
        name = Path(img_path).name
        preds[name] = cap

    print(f"✓ Pred QLoRA: {len(preds)} caption terbaca.")
    return preds


# ============================================================
# METRIC HELPERS
# ============================================================
def compute_meteor(gts: List[str], preds: List[str]) -> float:
    scores = []
    for ref, hyp in zip(gts, preds):
        ref_tokens = word_tokenize(ref)
        hyp_tokens = word_tokenize(hyp)
        s = meteor_score([ref_tokens], hyp_tokens)
        scores.append(s)
    return sum(scores) / len(scores)


def build_coco_format(
    gts: List[str], preds: List[str]
) -> Tuple[dict, dict]:
    """
    Format untuk pycocoevalcap: {img_id: ["ref"]}, {img_id: ["hyp"]}.
    """
    gts_dict = {}
    res_dict = {}
    for i, (ref, hyp) in enumerate(zip(gts, preds)):
        gts_dict[i] = [ref]
        res_dict[i] = [hyp]
        res_dict[i] = [hyp]
    return gts_dict, res_dict


def compute_cider(gts: List[str], preds: List[str]) -> float:
    gts_dict, res_dict = build_coco_format(gts, preds)
    cider_scorer = Cider()
    score, _ = cider_scorer.compute_score(gts_dict, res_dict)
    return score


def compute_spice(gts: List[str], preds: List[str]) -> float:
    """
    SPICE pakai Java + SPICE.jar. Jika environment belum siap, kita tangkap error.
    """
    gts_dict, res_dict = build_coco_format(gts, preds)
    spice_scorer = Spice()
    try:
        score, _ = spice_scorer.compute_score(gts_dict, res_dict)
        return score
    except Exception as e:
        print("\n[PERINGATAN] SPICE gagal dihitung:", e)
        print("Pastikan Java dan SPICE.jar sudah terinstall & path-nya benar.")
        return None


def compute_bertscore(gts: List[str], preds: List[str], lang: str = "id") -> float:
    P, R, F1 = bert_score(
        preds,
        gts,
        lang=lang,
        rescale_with_baseline=True,
        device=BERT_DEVICE,
    )
    return float(F1.mean().item())


# ============================================================
# SIMPAN KE EXCEL
# ============================================================
def save_metrics_to_excel(metrics: dict, excel_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics QLoRA ID"

    ws.append(list(metrics.keys()))   # header
    ws.append(list(metrics.values())) # satu baris nilai

    wb.save(excel_path)
    print(f"\n✓ Metrics disimpan ke: {excel_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    if not IMG_DIR.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {IMG_DIR}")

    # 1. load GT ID
    gt_entries = load_gt_id(LABEL_ID_PATH)
    gt_dict = {e["image"]: e["caption"] for e in gt_entries}

    # 2. load prediksi QLoRA
    pred_dict = load_qlora_preds(PRED_QLORA_PATH)

    # 3. ambil irisan gambar yang ada GT & Pred
    common_images = sorted(set(gt_dict.keys()) & set(pred_dict.keys()))
    if not common_images:
        raise RuntimeError("Tidak ada gambar yang punya GT ID dan prediksi QLoRA sekaligus.")

    print(f"\nTotal gambar untuk evaluasi QLoRA ID: {len(common_images)}")

    all_gt_id = [gt_dict[name] for name in common_images]
    all_pred_id = [pred_dict[name] for name in common_images]

    print("\n=== HITUNG METRIK QLORA (INDONESIA) ===")

    # METEOR
    meteor_id = compute_meteor(all_gt_id, all_pred_id)
    # CIDEr
    cider_id = compute_cider(all_gt_id, all_pred_id)
    # BERTScore
    bert_id = compute_bertscore(all_gt_id, all_pred_id, lang="id")
    # SPICE
    spice_id = compute_spice(all_gt_id, all_pred_id)

    print("\n=== HASIL METRIK QLORA (INDONESIA) ===")
    print(f"METEOR       : {meteor_id:.4f}")
    print(f"CIDEr        : {cider_id:.4f}")
    print(f"BERTScore-F1 : {bert_id:.4f}")
    print(f"SPICE        : {spice_id if spice_id is not None else 'N/A'}")

    metrics = {
        "METEOR_ID_QLORA": meteor_id,
        "CIDEr_ID_QLORA": cider_id,
        "BERTScore_ID_QLORA": bert_id,
        "SPICE_ID_QLORA": spice_id,
        "NUM_IMAGES": len(common_images),
    }
    save_metrics_to_excel(metrics, EXCEL_PATH)


if __name__ == "__main__":
    main()
