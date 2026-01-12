# scripts/inference_qlora.py

import json
import random
import textwrap
from pathlib import Path

import torch
from PIL import Image
import matplotlib.pyplot as plt

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# CONFIG
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES = 16  # jumlah gambar yang mau ditampilkan

BASE_MODEL = "Salesforce/blip2-opt-2.7b"
LORA_DIR = "models/blip2_id_qlora_final"

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "cleaned_images"
LABEL_ID = BASE_DIR / "data" / "labels" / "test_gt_id_bilingual.json"


# ============================================================
# UTIL: WRAP CAPTION SUPAYA TIDAK PANJANG KE SAMPING
# ============================================================
def wrap_caption(text: str, width: int = 40) -> str:
    """
    Bungkus caption otomatis agar tidak kepanjangan (auto line wrap).
    - width = maksimal karakter per baris.
    """
    if not text:
        return ""
    return textwrap.fill(text.strip(), width=width)


# ============================================================
# LOAD QLORA MODEL
# ============================================================
def load_blip2_qlora():
    print("[LOAD] Base model:", BASE_MODEL)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base = Blip2ForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    print("[LOAD] Applying LoRA:", LORA_DIR)
    model = PeftModel.from_pretrained(base, LORA_DIR)
    model.eval()

    processor = Blip2Processor.from_pretrained(BASE_MODEL)

    device = next(model.parameters()).device
    print("[DEVICE MODEL]", device)

    return processor, model, device


# ============================================================
# GENERATE CAPTION (QLORA)
# ============================================================
def generate_caption(processor, model, device, images):
    """
    Generate caption Bahasa Indonesia dari BLIP-2 + QLoRA.
    Tidak memakai prompt teks (text="").
    """
    texts = [""] * len(images)  # no prompt

    with torch.no_grad():
        inputs = processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        out = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=3,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
        )

        caps = processor.tokenizer.batch_decode(out, skip_special_tokens=True)
        caps = [c.strip() for c in caps]

    return caps


# ============================================================
# LOAD GROUND TRUTH ID
# ============================================================
def load_gt(path: Path):
    """
    Baca GT Bahasa Indonesia.
    Mendukung beberapa nama field untuk image/caption.
    Return: dict {image_name: caption_id}
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}

    for item in data:
        # beberapa kemungkinan nama field gambar
        img = (
            item.get("image")
            or item.get("image_path")
            or item.get("image_id")
            or item.get("file_name")
        )

        # karena ini GT Bahasa Indonesia, prioritaskan caption_id
        cap = (
            item.get("caption_id")
            or item.get("caption")
            or item.get("text")
            or item.get("sentence")
        )

        if not img or not cap:
            continue

        img_name = Path(img).name
        out[img_name] = cap

    if not out:
        raise RuntimeError(
            f"Tidak ada pasangan image/caption yang valid di {path}. "
            "Cek lagi struktur JSON GT kamu."
        )

    print(f"[GT] Loaded {len(out)} image-caption pairs from {path.name}")
    return out


# ============================================================
# MAIN
# ============================================================
def main():
    print("DEVICE RUNTIME:", DEVICE)

    if not IMG_DIR.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {IMG_DIR}")

    # 1. Load GT Bahasa Indonesia
    gt_id = load_gt(LABEL_ID)
    all_imgs = sorted(list(gt_id.keys()))

    if not all_imgs:
        raise RuntimeError("Tidak ada gambar yang cocok dengan GT ID.")

    # 2. Pilih subset random
    random.seed(42)
    random.shuffle(all_imgs)
    chosen = all_imgs[:N_SAMPLES]

    print(f"[INFO] Menampilkan {len(chosen)} gambar contoh.\n")

    # 3. Load gambar
    imgs = []
    for name in chosen:
        img_path = IMG_DIR / name
        if not img_path.is_file():
            print(f"[SKIP] File tidak ditemukan: {img_path}")
            continue
        imgs.append(Image.open(img_path).convert("RGB"))

    # 4. Load model QLoRA
    processor, model, model_device = load_blip2_qlora()

    # 5. Inference
    preds = generate_caption(processor, model, model_device, imgs)

    # 6. Cetak ke terminal
    print("\n=== INFERENCE QLORA (GT vs PRED) ===\n")
    for i, name in enumerate(chosen):
        if i >= len(preds):
            break
        print(f"[{i+1}] {name}")
        print("  GT_ID   :", gt_id[name])
        print("  QLORA   :", preds[i])
        print("-" * 90)

    # 7. Tampilkan grid 4x4 dengan caption auto-wrap
    cols = 4
    rows = 4
    fig, axes = plt.subplots(rows, cols, figsize=(14, 14))
    axes = axes.flatten()

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")

        if i < len(imgs) and i < len(preds):
            ax.imshow(imgs[i])

            cap_wrapped = wrap_caption(preds[i], width=40)

            ax.set_title(
                cap_wrapped,
                fontsize=9,
                loc="center",
                pad=6,
            )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
