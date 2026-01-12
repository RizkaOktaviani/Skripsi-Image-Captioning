import os
import json
import random
from pathlib import Path

from PIL import Image
import torch
import matplotlib.pyplot as plt

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    BlipImageProcessor,
    T5Tokenizer,
)
from transformers import MarianTokenizer, MarianMTModel


# ============================================================
# KONFIGURASI
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES = 16  # jumlah gambar yang mau ditampilkan

BLIP2_MODEL_NAME = "Salesforce/blip2-flan-t5-xl"
MARIAN_MODEL_NAME = "Helsinki-NLP/opus-mt-en-id"

BASE_DIR = Path(__file__).resolve().parent.parent

# SESUAIKAN DENGAN FOLDER GAMBARMU
IMG_DIR = BASE_DIR / "data" / "cleaned_images"

LABEL_EN_PATH = BASE_DIR / "data" / "labels" / "test_gt_en_bilingual.json"
LABEL_ID_PATH = BASE_DIR / "data" / "labels" / "test_gt_id_bilingual.json"


# ============================================================
# FUNGSI BACA LABEL (support .jpg/.png)
# ============================================================
def load_labels(path):
    path = Path(path)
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
        original_name = e["image"]
        img_path = IMG_DIR / original_name

        if img_path.is_file():
            valid_entries.append(e)
            continue

        # kalau di label .jpg tapi di folder .png / sebaliknya
        stem = Path(original_name).stem
        found_name = None
        for ext in [".png", ".jpg", ".jpeg", ".JPG", ".PNG"]:
            cand = IMG_DIR / f"{stem}{ext}"
            if cand.is_file():
                found_name = cand.name
                break

        if found_name is not None:
            valid_entries.append({"image": found_name, "caption": e["caption"]})

    if not valid_entries:
        raise RuntimeError(
            f"Tidak ada pasangan gambar-caption yang valid dari {path}.\n"
            f"Cek lagi nama file di label dan di folder gambar: {IMG_DIR}"
        )

    print(f"✓ {path.name}: {len(valid_entries)} pasangan gambar-caption valid.")
    return valid_entries


# ============================================================
# LOAD MODEL
# ============================================================
def load_models():
    print(f"\nMemuat BLIP2: {BLIP2_MODEL_NAME}")

    # 1) Image processor (vision)
    vision_processor = BlipImageProcessor.from_pretrained(BLIP2_MODEL_NAME)

    # 2) T5 tokenizer versi lambat (bukan Fast/Rust)
    text_tokenizer = T5Tokenizer.from_pretrained(
        BLIP2_MODEL_NAME,
        use_fast=False   # <-- ini yang penting, matikan fast tokenizer
    )

    # 3) Rangkai jadi Blip2Processor manual
    blip_processor = Blip2Processor(
        tokenizer=text_tokenizer,
        image_processor=vision_processor,
    )

    # 4) Load model BLIP2
    blip_model = Blip2ForConditionalGeneration.from_pretrained(
        BLIP2_MODEL_NAME
    ).to(DEVICE)
    blip_model.eval()

    print(f"Memuat MarianMT EN->ID: {MARIAN_MODEL_NAME}")
    mt_tokenizer = MarianTokenizer.from_pretrained(MARIAN_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(MARIAN_MODEL_NAME).to(DEVICE)
    mt_model.eval()

    return blip_processor, blip_model, mt_tokenizer, mt_model


# ============================================================
# INFERENCE BLIP2 (EN)
# ============================================================
def generate_captions_en(blip_processor, blip_model, images_pil):
    with torch.no_grad():
        prompts = ["a photo of"] * len(images_pil)
        inputs = blip_processor(
            images=images_pil,
            text=prompts,
            return_tensors="pt",
            padding=True,
        ).to(DEVICE)

        outputs = blip_model.generate(
            **inputs,
            max_new_tokens=40,
        )

        captions = blip_processor.batch_decode(outputs, skip_special_tokens=True)
        captions = [c.strip() for c in captions]
    return captions


# ============================================================
# TRANSLASI EN -> ID
# ============================================================
def translate_en_to_id(mt_tokenizer, mt_model, texts_en):
    with torch.no_grad():
        inputs = mt_tokenizer(
            texts_en,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(DEVICE)

        outputs = mt_model.generate(
            **inputs,
            max_new_tokens=80,
        )

        texts_id = mt_tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return [t.strip() for t in texts_id]


# ============================================================
# UTIL KECIL: potong caption biar judul nggak kepanjangan
# ============================================================
def shorten(text, max_len=60):
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


# ============================================================
# MAIN
# ============================================================
def main():
    print(f"Device yang dipakai: {DEVICE}")
    if not IMG_DIR.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {IMG_DIR}")

    # 1. Load label EN & ID
    entries_en = load_labels(LABEL_EN_PATH)
    entries_id = load_labels(LABEL_ID_PATH)

    gt_en_dict = {e["image"]: e["caption"] for e in entries_en}
    gt_id_dict = {e["image"]: e["caption"] for e in entries_id}

    # 2. Cari gambar yang punya GT EN & GT ID
    common_images = sorted(set(gt_en_dict.keys()) & set(gt_id_dict.keys()))
    if not common_images:
        raise RuntimeError("Tidak ada gambar yang punya GT EN dan GT ID sekaligus.")

    print(f"Total gambar dengan GT EN & ID: {len(common_images)}")

    random.seed(42)
    random.shuffle(common_images)
    n = min(N_SAMPLES, len(common_images))
    chosen_images = common_images[:n]

    print(f"\nDipilih {n} gambar untuk inference.\n")

    images_pil = []
    img_names = []
    gts_en = []
    gts_id = []

    for img_name in chosen_images:
        img_path = IMG_DIR / img_name
        image = Image.open(img_path).convert("RGB")

        images_pil.append(image)
        img_names.append(img_name)
        gts_en.append(gt_en_dict[img_name])
        gts_id.append(gt_id_dict[img_name])

    # 3. Load model
    blip_processor, blip_model, mt_tokenizer, mt_model = load_models()

    # 4. Inference EN
    print("\n=== Generating English captions (BLIP2) ===")
    pred_en = generate_captions_en(blip_processor, blip_model, images_pil)

    # 5. Translate ke ID
    print("\n=== Translating to Indonesian (MarianMT) ===")
    pred_id = translate_en_to_id(mt_tokenizer, mt_model, pred_en)

    # 6. Cetak teks di terminal
    print("\n=== HASIL INFERENCE (EN & ID, GT vs PRED) ===\n")
    for i in range(n):
        print(f"[{i+1}] {img_names[i]}")
        print(f"  GT_EN   : {gts_en[i]}")
        print(f"  PRED_EN : {pred_en[i]}")
        print()
        print(f"  GT_ID   : {gts_id[i]}")
        print(f"  PRED_ID : {pred_id[i]}")
        print("-" * 90)

    # 7. Tampilkan grid 4x4
    cols = 4
    rows = 4  # kita fix 4x4 untuk 16 gambar
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))
    axes = axes.flatten()

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")

        if i < n:
            ax.imshow(images_pil[i])
            title_en = shorten(pred_en[i], max_len=50)
            title_id = shorten(pred_id[i], max_len=50)
            ax.set_title(f"EN: {title_en}\nID: {title_id}", fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
