# -*- coding: utf-8 -*-
"""
Generate caption Bahasa Indonesia dengan BLIP-2 + QLoRA (fine-tuned).

- Base model  : Salesforce/blip2-opt-2.7b
- LoRA dir    : models/blip2_id_qlora_final
- Input       : daftar path gambar (train/val/test) dari file split .txt
- Output      : JSONL, satu baris per gambar

Contoh output:
{"image_path": "data/cleaned_images/xxx.jpg",
 "caption_id_qlora": "seorang siswa sedang membaca buku di kelas"}

Mode:
- raw   : caption apa adanya (untuk METRIK skripsi)
- short : caption dipendekkan 1 kalimat (untuk tampilan manusia)
"""

import argparse
import json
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
# UTIL: bersihkan repetisi kata
# ----------------------------

def clean_repetition(text: str) -> str:
    """
    Hapus pengulangan kata berurutan yang sama persis.
    Contoh: "laut laut laut biru" -> "laut biru"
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


def shorten_for_humans(text: str, max_words: int = 12) -> str:
    """
    Pendekkan caption untuk dibaca manusia:
    - potong sampai titik pertama (kalimat pertama)
    - batasi maksimal max_words kata
    """
    if not text:
        return text.strip()

    t = text.strip()

    # potong sampai titik pertama
    idx = t.find(".")
    if idx != -1:
        t = t[:idx]

    words = t.split()
    if len(words) > max_words:
        words = words[:max_words]

    return " ".join(words).strip()


# ----------------------------
# LOAD BLIP-2 + LoRA (ID)
# ----------------------------

def load_blip2_qlora(base_model_id: str, lora_dir: Path):
    print(f"[LOAD] Base model: {base_model_id}")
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

    print(f"[LOAD] LoRA: {lora_dir}")
    model = PeftModel.from_pretrained(base, lora_dir)
    model.eval()

    processor = Blip2Processor.from_pretrained(base_model_id)
    device = next(model.parameters()).device

    print("[DEVICE]", device)
    return processor, model, device


# ----------------------------
# GENERATE CAPTION ID (NO PROMPT)
# ----------------------------

def generate_captions_id(
    processor,
    model,
    device,
    images: List[Image.Image],
    mode: str = "raw",
) -> List[str]:
    """
    mode:
      - raw   : output apa adanya (hanya clean_repetition)
      - short : clean_repetition + shorten_for_humans
    """
    if not images:
        return []

    texts = [""] * len(images)  # TIDAK pakai prompt

    with torch.no_grad():
        inputs = processor(
            images=images,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        out_ids = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,          # greedy + beam (deterministic)
            num_beams=3,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
        )

        caps = processor.tokenizer.batch_decode(
            out_ids,
            skip_special_tokens=True,
        )

    # strip spasi dan bersihkan pengulangan kata
    caps = [c.strip() for c in caps]
    caps = [clean_repetition(c) for c in caps]

    if mode == "short":
        caps = [shorten_for_humans(c, max_words=12) for c in caps]

    return caps


# ----------------------------
# MAIN: LOOP SPLIT -> JSONL
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="file txt berisi path gambar (relatif)")
    ap.add_argument("--images_root", required=True, help="root folder dataset (mis: .)")
    ap.add_argument("--out", required=True, help="output jsonl (mis: data/labels/captions_id_test_qlora.jsonl)")
    ap.add_argument("--base_model_id", default="Salesforce/blip2-opt-2.7b")
    ap.add_argument("--lora_dir", default="models/blip2_id_qlora_final")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument(
        "--mode",
        choices=["raw", "short"],
        default="raw",
        help="raw=untuk metrik, short=untuk tampilan manusia",
    )
    ap.add_argument("--resume", action="store_true", help="skip yang sudah ada di output")
    args = ap.parse_args()

    split_path = Path(args.split)
    images_root = Path(args.images_root)
    out_path = Path(args.out)
    lora_dir = Path(args.lora_dir)

    rel_paths = split_path.read_text(encoding="utf-8").splitlines()
    rel_paths = [p.strip() for p in rel_paths if p.strip()]

    print(f"[INFO] total path di split: {len(rel_paths)}")
    print(f"[INFO] mode: {args.mode}")

    processed = set()
    if args.resume and out_path.is_file():
        print(f"[RESUME] baca output lama: {out_path}")
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(line)
                processed.add(obj["image_path"])
            except Exception:
                continue
        print(f"[RESUME] sudah pernah diproses: {len(processed)}")

    mode = "a" if (args.resume and out_path.is_file()) else "w"
    fout = out_path.open(mode, encoding="utf-8")

    processor, model, device = load_blip2_qlora(args.base_model_id, lora_dir)

    total = len(rel_paths)
    batch = args.batch
    done = 0
    skipped = 0

    for i in range(0, total, batch):
        batch_rel = rel_paths[i:i+batch]

        if processed:
            batch_rel = [p for p in batch_rel if p not in processed]
            if not batch_rel:
                continue

        images = []
        valid_rel = []

        for rel in batch_rel:
            img_path = images_root / rel
            try:
                img = Image.open(img_path).convert("RGB")
                images.append(img)
                valid_rel.append(rel)
            except (FileNotFoundError, UnidentifiedImageError) as e:
                print(f"[SKIP] {rel} -> {e}")
                skipped += 1

        if not images:
            continue

        caps = generate_captions_id(processor, model, device, images, mode=args.mode)

        for rel, cap in zip(valid_rel, caps):
            obj = {
                "image_path": rel,
                "caption_id_qlora": cap,
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            done += 1

        print(f"[BATCH] {i}/{total} -> processed: {done}, skipped: {skipped}")

    fout.close()
    print(f"[DONE] total diproses: {done}, skipped: {skipped}")
    print(f"[OUT] disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
