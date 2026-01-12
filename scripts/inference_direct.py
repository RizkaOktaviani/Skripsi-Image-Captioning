import os
from pathlib import Path
from PIL import Image
import torch

from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import MarianTokenizer, MarianMTModel


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model
BLIP2_MODEL_NAME = "Salesforce/blip2-flan-t5-xl"
MARIAN_MODEL_NAME = "Helsinki-NLP/opus-mt-en-id"

# Folder gambar langsung (PNG/JPG bebas)
BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "cleaned_images"


def load_models():
    print("Loading BLIP2...")
    blip_processor = Blip2Processor.from_pretrained(BLIP2_MODEL_NAME)
    blip_model = Blip2ForConditionalGeneration.from_pretrained(BLIP2_MODEL_NAME).to(DEVICE)

    print("Loading MarianMT...")
    mt_tokenizer = MarianTokenizer.from_pretrained(MARIAN_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(MARIAN_MODEL_NAME).to(DEVICE)

    blip_model.eval()
    mt_model.eval()

    return blip_processor, blip_model, mt_tokenizer, mt_model


def infer_image(image_path, blip_processor, blip_model, mt_tokenizer, mt_model):
    img = Image.open(image_path).convert("RGB")

    # BLIP2 → Inggris
    inputs = blip_processor(img, "a photo of", return_tensors="pt").to(DEVICE)
    output = blip_model.generate(**inputs, max_new_tokens=40)
    caption_en = blip_processor.decode(output[0], skip_special_tokens=True)

    # Marian → Indonesia
    inp_id = mt_tokenizer(caption_en, return_tensors="pt").to(DEVICE)
    out_id = mt_model.generate(**inp_id, max_new_tokens=60)
    caption_id = mt_tokenizer.decode(out_id[0], skip_special_tokens=True)

    return caption_en, caption_id


def main():
    print(f"Menggunakan device: {DEVICE}")

    # Load model
    blip_processor, blip_model, mt_tokenizer, mt_model = load_models()

    # Scan semua gambar PNG/JPG
    all_imgs = [
        f for f in os.listdir(IMG_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not all_imgs:
        print("Tidak ada gambar PNG/JPG di folder.")
        return

    print(f"Menemukan {len(all_imgs)} gambar.")
    print("Memulai inference...\n")

    for img_name in all_imgs:
        img_path = IMG_DIR / img_name
        print(f"=== {img_name} ===")

        pred_en, pred_id = infer_image(img_path, blip_processor, blip_model,
                                       mt_tokenizer, mt_model)

        print("EN :", pred_en)
        print("ID :", pred_id)
        print("-" * 60)


if __name__ == "__main__":
    main()
