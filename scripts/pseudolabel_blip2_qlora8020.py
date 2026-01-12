# -*- coding: utf-8 -*-
"""
Generate caption Bahasa Inggris (EN) dengan BLIP-2 + QLoRA (fine-tuned).

- Base model  : dibaca dari adapter_config.json (fallback: Salesforce/blip2-opt-2.7b)
- LoRA dir    : models/blip2_en_qlora_8020/best_epoch23
- Input       : daftar path gambar dari data/splits8020/test.txt
- Output      : data/labels/captions_en_qlora_test8020.jsonl  (overwrite)

Contoh output:
{"image_path": "data/cleaned_images/xxx.jpg",
 "caption_en_qlora": "a boy reading a book in the classroom"}
"""

import json
import os
from pathlib import Path
from typing import List

import torch
from PIL import Image, UnidentifiedImageError

from transformers import (
    Blip2ForConditionalGeneration,
    Blip2Processor,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ----------------------------
# CONFIG KONSTAN
# ----------------------------

SPLIT_PATH = Path("data/splits8020/test.txt")
IMAGES_ROOT = Path(".")
LORA_DIR = Path("models/blip2_en_qlora_8020/best_epoch23")
OUT_PATH = Path("data/labels/captions_en_qlora_test8020.jsonl")

BATCH_SIZE = 6        # sesuaikan dengan VRAM
MAX_NEW_TOKENS = 35   # panjang caption


# ----------------------------
# UTIL: bersihkan repetisi kata
# ----------------------------

def clean_repetition(text: str) -> str:
    """
    Hapus pengulangan kata berurutan yang sama persis.
    Contoh: "blue blue blue sky" -> "blue sky"
    """
    if not text:
        return text

    words = text.strip().split()
    if not words:
        return text

    cleaned = [words[0]]
    for w in words[1:]:
        if w != cleaned[-1]:
            cleaned.append(w)

    return " ".join(cleaned)


# ----------------------------
# LOAD BLIP-2 + LoRA (EN)
# ----------------------------

def load_blip2_en_qlora(lora_dir: Path):
    # baca base_model dari adapter_config.json
    adapter_cfg_path = lora_dir / "adapter_config.json"
    if adapter_cfg_path.is_file():
        with adapter_cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        base_model_id = cfg.get("base_model_name_or_path", "Salesforce/blip2-opt-2.7b")
    else:
        base_model_id = "Salesforce/blip2-opt-2.7b"

    print(f"[LOAD] Base model: {base_model_id}")
    print(f"[LOAD] LoRA dir : {lora_dir}")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base = Blip2ForConditionalGeneration.from_pretrained(
        base_model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(base, lora_dir)
    model.eval()

    processor = Blip2Processor.from_pretrained(base_model_id)
    device = next(model.parameters()).device

    print("[DEVICE]", device)
    return processor, model, device


# ----------------------------
# GENERATE CAPTION EN
# ----------------------------

def generate_captions_en(
    processor,
    model,
    device,
    images: List[Image.Image],
) -> List[str]:
    if not images:
        return []

    # TIDAK pakai prompt – sama seperti inference_qlora.py (Bahasa Indonesia)
    texts = [""] * len(images)

    with torch.no_grad():
        inputs = processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(device)


        out_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,           # deterministik (beam)
            num_beams=3,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
        )

        caps = processor.tokenizer.batch_decode(
            out_ids,
            skip_special_tokens=True,
        )

    caps = [clean_repetition(c.strip()) for c in caps]
    return caps


# ----------------------------
# MAIN LOOP
# ----------------------------

def main():
    # baca daftar path dari split test
    rel_paths = SPLIT_PATH.read_text(encoding="utf-8").splitlines()
    rel_paths = [p.strip() for p in rel_paths if p.strip()]

    print(f"[INFO] total path di split test: {len(rel_paths)}")
    print(f"[INFO] output akan OVERWRITE: {OUT_PATH}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fout = OUT_PATH.open("w", encoding="utf-8")  # TANPA RESUME: selalu tulis dari awal

    processor, model, device = load_blip2_en_qlora(LORA_DIR)

    total = len(rel_paths)
    done = 0
    skipped = 0

    for i in range(0, total, BATCH_SIZE):
        batch_rel = rel_paths[i:i + BATCH_SIZE]

        images = []
        valid_rel = []

        for rel in batch_rel:
            img_path = IMAGES_ROOT / rel
            try:
                img = Image.open(img_path).convert("RGB")
                images.append(img)
                valid_rel.append(rel)
            except (FileNotFoundError, UnidentifiedImageError) as e:
                print(f"[SKIP] {rel} -> {e}")
                skipped += 1

        if not images:
            continue

        caps = generate_captions_en(processor, model, device, images)

        for rel, cap in zip(valid_rel, caps):
            obj = {
                "image_path": rel,
                "caption_en_qlora": cap,
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            done += 1

        print(f"[BATCH] {i}/{total} -> processed: {done}, skipped: {skipped}")

    fout.close()
    print(f"[DONE] total diproses: {done}, skipped: {skipped}")
    print(f"[OUT] disimpan ke: {OUT_PATH}")


if __name__ == "__main__":
    main()
