import json
from pathlib import Path
from typing import List, Tuple

from PIL import Image
import torch

from transformers import (
    Blip2ForConditionalGeneration,
    BlipImageProcessor,
    T5Tokenizer,
)
from transformers import MarianTokenizer, MarianMTModel

from nltk.translate.meteor_score import meteor_score
from bert_score import score as bert_score
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice
from openpyxl import Workbook
from nltk.tokenize import word_tokenize


# ============================================================
# KONFIGURASI
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BERT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device dipakai:", DEVICE)

# Kalau XL masih rewel / berat, kamu bisa GANTI jadi:
# "Salesforce/blip2-flan-t5-large" atau "Salesforce/blip2-flan-t5-base"
BLIP2_MODEL_NAME = "Salesforce/blip2-flan-t5-xl"
MARIAN_MODEL_NAME = "Helsinki-NLP/opus-mt-en-id"

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "cleaned_images"

LABEL_EN_PATH = BASE_DIR / "data" / "labels" / "test_gt_en_bilingual.json"
LABEL_ID_PATH = BASE_DIR / "data" / "labels" / "test_gt_id_bilingual.json"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXCEL_PATH = OUTPUT_DIR / "metrics_summary.xlsx"


# ============================================================
# FUNGSI BACA LABEL
# ============================================================
def load_labels(path: Path):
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
        entries.append({"image": img_name, "caption": cap})

    valid_entries = []
    for e in entries:
        name = e["image"]
        img_path = IMG_DIR / name

        if img_path.is_file():
            valid_entries.append(e)
            continue

        # coba alternate ext
        stem = Path(name).stem
        found = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
            cand = IMG_DIR / f"{stem}{ext}"
            if cand.is_file():
                found = cand.name
                break

        if found:
            valid_entries.append({"image": found, "caption": e["caption"]})

    print(f"✓ {path.name}: {len(valid_entries)} pasangan gambar-caption valid.")
    return valid_entries


# ============================================================
# LOAD MODEL (BLIP2 + Marian, pakai slow tokenizer)
# ============================================================
class SimpleBlip2Processor:
    """Processor sederhana untuk BLIP2: image_processor + T5Tokenizer (slow)."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __call__(self, images, text, return_tensors="pt", padding=True):
        pixel_values = self.image_processor(
            images=images,
            return_tensors=return_tensors,
        ).pixel_values
        text_inputs = self.tokenizer(
            text,
            return_tensors=return_tensors,
            padding=padding,
        )
        text_inputs["pixel_values"] = pixel_values
        return text_inputs

    def batch_decode(self, sequences, skip_special_tokens=True):
        return self.tokenizer.batch_decode(
            sequences,
            skip_special_tokens=skip_special_tokens,
        )


def load_models():
    print(f"\nMemuat BLIP2: {BLIP2_MODEL_NAME}")

    vision_processor = BlipImageProcessor.from_pretrained(BLIP2_MODEL_NAME)
    text_tokenizer = T5Tokenizer.from_pretrained(
        BLIP2_MODEL_NAME,
        use_fast=False,  # penting: jangan pakai fast tokenizer
    )

    blip_processor = SimpleBlip2Processor(
        image_processor=vision_processor,
        tokenizer=text_tokenizer,
    )

    # kosongkan cache GPU dulu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # gunakan float16 kalau di CUDA, supaya lebih ringan
    blip_dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    blip_model = Blip2ForConditionalGeneration.from_pretrained(
        BLIP2_MODEL_NAME,
        torch_dtype=blip_dtype,
        low_cpu_mem_usage=True,  # supaya hemat RAM
    ).to(DEVICE)
    blip_model.eval()

    print(f"Memuat MarianMT EN->ID: {MARIAN_MODEL_NAME}")
    mt_tokenizer = MarianTokenizer.from_pretrained(MARIAN_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(MARIAN_MODEL_NAME).to(DEVICE)
    mt_model.eval()

    return blip_processor, blip_model, mt_tokenizer, mt_model


# ============================================================
# INFERENCE FUNCTIONS
# ============================================================
def generate_captions_en(
    processor, model, images_pil: List[Image.Image]
) -> List[str]:
    with torch.no_grad():
        prompts = ["a photo of"] * len(images_pil)
        inputs = processor(
            images=images_pil,
            text=prompts,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=40)
        caps = processor.batch_decode(outputs, skip_special_tokens=True)
    return [c.strip() for c in caps]


def translate_en_to_id(tokenizer, model, texts: List[str]) -> List[str]:
    with torch.no_grad():
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(DEVICE)
        out = model.generate(**encoded, max_new_tokens=80)
        ids = tokenizer.batch_decode(out, skip_special_tokens=True)
    return [t.strip() for t in ids]


# ============================================================
# METRIC HELPERS
# ============================================================
def compute_meteor(gts: List[str], preds: List[str]) -> float:
    scores = []
    for ref, hyp in zip(gts, preds):
        # tokenize sederhana, boleh pakai .split() juga
        ref_tokens = word_tokenize(ref)
        hyp_tokens = word_tokenize(hyp)

        # meteor_score sekarang butuh token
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


def compute_bertscore(gts: List[str], preds: List[str], lang: str = "en") -> float:
    # bert-score jalan di GPU kalau BERT_DEVICE = 'cuda'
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
    ws.title = "Metrics Summary"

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

    # 1. load label
    entries_en = load_labels(LABEL_EN_PATH)
    entries_id = load_labels(LABEL_ID_PATH)

    gt_en_dict = {e["image"]: e["caption"] for e in entries_en}
    gt_id_dict = {e["image"]: e["caption"] for e in entries_id}

    common_images = sorted(set(gt_en_dict.keys()) & set(gt_id_dict.keys()))
    if not common_images:
        raise RuntimeError("Tidak ada gambar yang punya GT EN dan GT ID sekaligus.")

    print(f"\nTotal gambar untuk evaluasi: {len(common_images)}")

    # 2. load model
    blip_processor, blip_model, mt_tokenizer, mt_model = load_models()

    # 3. inference semua gambar (batch biar hemat VRAM)
    BATCH_SIZE = 8
    all_gt_en, all_pred_en = [], []
    all_gt_id, all_pred_id = [], []

    for i in range(0, len(common_images), BATCH_SIZE):
        batch_names = common_images[i : i + BATCH_SIZE]
        images_pil = []
        gts_en_batch = []
        gts_id_batch = []

        for name in batch_names:
            img_path = IMG_DIR / name
            img = Image.open(img_path).convert("RGB")
            images_pil.append(img)
            gts_en_batch.append(gt_en_dict[name])
            gts_id_batch.append(gt_id_dict[name])

        # prediksi EN
        preds_en_batch = generate_captions_en(blip_processor, blip_model, images_pil)
        # translasi ke ID
        preds_id_batch = translate_en_to_id(mt_tokenizer, mt_model, preds_en_batch)

        all_gt_en.extend(gts_en_batch)
        all_pred_en.extend(preds_en_batch)
        all_gt_id.extend(gts_id_batch)
        all_pred_id.extend(preds_id_batch)

        print(
            f"Processed {min(i + BATCH_SIZE, len(common_images))}/{len(common_images)} images...",
            end="\r",
        )

    print("\n\n=== HITUNG METRIK ===")

    # 4. METEOR
    meteor_en = compute_meteor(all_gt_en, all_pred_en)
    meteor_id = compute_meteor(all_gt_id, all_pred_id)

    # 5. CIDEr
    cider_en = compute_cider(all_gt_en, all_pred_en)
    cider_id = compute_cider(all_gt_id, all_pred_id)

    # 6. BERTScore
    bert_en = compute_bertscore(all_gt_en, all_pred_en, lang="en")
    bert_id = compute_bertscore(all_gt_id, all_pred_id, lang="id")

    # 7. SPICE
    spice_en = compute_spice(all_gt_en, all_pred_en)
    spice_id = compute_spice(all_gt_id, all_pred_id)

    print("\n=== HASIL METRIK (ENGLISH) ===")
    print(f"METEOR       : {meteor_en:.4f}")
    print(f"CIDEr        : {cider_en:.4f}")
    print(f"BERTScore-F1 : {bert_en:.4f}")
    print(f"SPICE        : {spice_en if spice_en is not None else 'N/A'}")

    print("\n=== HASIL METRIK (INDONESIA) ===")
    print(f"METEOR       : {meteor_id:.4f}")
    print(f"CIDEr        : {cider_id:.4f}")
    print(f"BERTScore-F1 : {bert_id:.4f}")
    print(f"SPICE        : {spice_id if spice_id is not None else 'N/A'}")

    metrics = {
        "METEOR_EN": meteor_en,
        "CIDEr_EN": cider_en,
        "BERTScore_EN": bert_en,
        "SPICE_EN": spice_en,
        "METEOR_ID": meteor_id,
        "CIDEr_ID": cider_id,
        "BERTScore_ID": bert_id,
        "SPICE_ID": spice_id,
        "NUM_IMAGES": len(common_images),
    }
    save_metrics_to_excel(metrics, EXCEL_PATH)


if __name__ == "__main__":
    main()
