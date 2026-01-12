import os
import json
import random
from pathlib import Path
import textwrap

from PIL import Image
import torch
import matplotlib.pyplot as plt

from transformers import (
    Blip2ForConditionalGeneration,
    Blip2Processor,
    BitsAndBytesConfig,
)
from transformers import MarianTokenizer, MarianMTModel
from peft import PeftModel

# ============================================================
# KONFIGURASI
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES = 16  # jumlah gambar yang mau ditampilkan (4x4)

BASE_DIR = Path(__file__).resolve().parent.parent

# folder gambar
IMG_DIR = BASE_DIR / "data" / "cleaned_images"

# GT bilingual
LABEL_EN_PATH = BASE_DIR / "data" / "labels" / "test_gt_en_bilingual.json"
LABEL_ID_PATH = BASE_DIR / "data" / "labels" / "test_gt_id_bilingual.json"

# QLoRA EN adapter
QLORA_DIR = BASE_DIR / "models" / "blip2_en_qlora_8020" / "best_epoch23"

# Marian EN→ID
MARIAN_MODEL_NAME = "Helsinki-NLP/opus-mt-en-id"

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"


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
# LOAD MODEL QLORA
# ============================================================
def load_models_qlora():
    # baca base model dari adapter_config.json
    adapter_cfg_path = QLORA_DIR / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Tidak menemukan adapter_config.json di {QLORA_DIR}")

    with adapter_cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    base_model_id = cfg.get("base_model_name_or_path", "Salesforce/blip2-opt-2.7b")

    print(f"\n[LOAD] Base model (QLoRA): {base_model_id}")
    print(f"[LOAD] LoRA dir          : {QLORA_DIR}")

    # Processor (otomatis pakai tokenizer & image processor yang cocok)
    blip_processor = Blip2Processor.from_pretrained(base_model_id)

    # 4-bit supaya hemat VRAM
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base_model = Blip2ForConditionalGeneration.from_pretrained(
        base_model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    blip_model = PeftModel.from_pretrained(base_model, QLORA_DIR)
    blip_model.eval()

    print(f"Memuat MarianMT EN->ID: {MARIAN_MODEL_NAME}")
    mt_tokenizer = MarianTokenizer.from_pretrained(MARIAN_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(
        MARIAN_MODEL_NAME,
        use_safetensors=True,  # penting biar gak kena issue torch.load
    ).to(DEVICE)
    mt_model.eval()

    device = next(blip_model.parameters()).device
    print("[DEVICE BLIP2]", device)
    print("[DEVICE MARIAN]", DEVICE)
    return blip_processor, blip_model, mt_tokenizer, mt_model


# ============================================================
# INFERENCE BLIP2 QLORA (EN)
# ============================================================
def generate_captions_en_qlora(blip_processor, blip_model, images_pil):
    # QLoRA waktu training tidak memakai prompt teks → inference juga kosong
    texts = [""] * len(images_pil)

    with torch.no_grad():
        inputs = blip_processor(
            images=images_pil,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(DEVICE)

        outputs = blip_model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=3,
            no_repeat_ngram_size=3,
            repetition_penalty=1.3,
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
# UTIL: bungkus caption multi-baris (tanpa memotong isi)
# ============================================================
def format_caption(en_text: str, id_text: str, max_chars: int = 60) -> str:
    """
    Bungkus teks EN dan ID supaya tidak kepanjangan ke samping.
    max_chars = kira-kira jumlah karakter per baris.
    """
    en_line = "EN: " + en_text.strip()
    id_line = "ID: " + id_text.strip()

    en_wrapped = "\n".join(textwrap.wrap(en_line, max_chars))
    id_wrapped = "\n".join(textwrap.wrap(id_line, max_chars))

    return en_wrapped + "\n" + id_wrapped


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

    print(f"\nDipilih {n} gambar untuk inference (QLoRA).\n")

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

    # 3. Load model QLoRA + Marian
    blip_processor, blip_model, mt_tokenizer, mt_model = load_models_qlora()

    # 4. Inference EN (QLoRA)
    print("\n=== Generating English captions (BLIP2 QLoRA) ===")
    pred_en = generate_captions_en_qlora(blip_processor, blip_model, images_pil)

    # 5. Translate ke ID
    print("\n=== Translating to Indonesian (MarianMT) ===")
    pred_id = translate_en_to_id(mt_tokenizer, mt_model, pred_en)

    # 6. Cetak teks di terminal
    print("\n=== HASIL INFERENCE QLORA (EN & ID, GT vs PRED) ===\n")
    for i in range(n):
        print(f"[{i+1}] {img_names[i]}")
        print(f"  GT_EN    : {gts_en[i]}")
        print(f"  PRED_EN  : {pred_en[i]}")
        print()
        print(f"  GT_ID    : {gts_id[i]}")
        print(f"  PRED_ID  : {pred_id[i]}")
        print("-" * 90)

    # 7. Tampilkan grid 4x4
    cols = 4
    rows = 4  # 4x4
    fig, axes = plt.subplots(rows, cols, figsize=(16, 24))  # cukup tinggi untuk caption
    axes = axes.flatten()

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")

        if i < n:
            ax.imshow(images_pil[i])

            # Bungkus caption EN & ID TANPA memotong
            cap_text = format_caption(pred_en[i], pred_id[i], max_chars=60)

            # Teks diletakkan di bawah gambar, multi-baris
            ax.text(
                0.5,
                -0.35,          # posisi di bawah gambar (boleh tweak -0.3 / -0.4)
                cap_text,
                fontsize=7,
                ha="center",
                va="top",
                transform=ax.transAxes,
            )

    # Tambah jarak vertikal antar subplot supaya caption tidak tabrakan
    plt.subplots_adjust(hspace=1.0)
    plt.show()


if __name__ == "__main__":
    main()
