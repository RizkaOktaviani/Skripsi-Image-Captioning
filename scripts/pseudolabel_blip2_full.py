# -*- coding: utf-8 -*-
"""
Pseudo-label caption EN (full) dari folder gambar.

Input  : data/cleaned_images  (rekursif: jpg/png/jpeg/webp/bmp)
Output : caption_en.full.jsonl (JSONL: 1 baris per gambar)

Contoh output:
{"image_path":"data/cleaned_images/xxx.jpg","caption_en":"a student reading a book in a classroom"}
"""

import os, json, argparse, re
from pathlib import Path
from PIL import Image
import torch
import tqdm

from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig

# Cache HF (opsional) - ubah kalau mau
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def postprocess(txt: str) -> str:
    s = (txt or "").strip()

    # ubah pola "noun - desc" -> "desc of noun"
    s = re.sub(r"^(.+?)\s*[-–]\s*(.+)$", r"\2 of \1", s)

    # hilangkan dash tersisa
    s = s.replace(" - ", " ").replace("–", " ").replace("-", " ")

    # deduplicate kata berurutan + rapikan spasi & tanda baca
    words = s.split()
    cleaned, last, dup = [], None, 0
    for w in words:
        if w == last:
            dup += 1
        else:
            dup = 0
        if dup < 2:
            cleaned.append(w)
        last = w

    s = " ".join(cleaned)
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def list_images(root: Path) -> list[Path]:
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    # biar urut stabil
    files.sort(key=lambda x: str(x).lower())
    return files


def load_done(out_path: Path) -> set[str]:
    done = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["image_path"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default=r"data/cleaned_images", help="Folder gambar (rekursif)")
    ap.add_argument("--out", default="data/labels/caption_en_full.jsonl", help="Output JSONL")
    ap.add_argument("--model_id", default="Salesforce/blip2-flan-t5-xl")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--prompt", default="Generate a short, descriptive caption.")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--resume", action="store_true", help="Skip yang sudah ada di output")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    out_path = Path(args.out)

    if not images_dir.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {images_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Daftar semua gambar
    img_paths = list_images(images_dir)
    print(f"[INFO] total gambar ditemukan: {len(img_paths)}")
    print(f"[INFO] output: {out_path}")

    # Load model (8-bit hemat VRAM)
    bnb = BitsAndBytesConfig(load_in_8bit=True)
    processor = Blip2Processor.from_pretrained(args.model_id)
    model = Blip2ForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb,
        device_map="auto",
        low_cpu_mem_usage=True,
    ).eval()
    device = next(model.parameters()).device
    print(f"[DEVICE] {device}")

    # Resume
    done = set()
    if args.resume and out_path.exists():
        done = load_done(out_path)
        print(f"[RESUME] sudah ada: {len(done)}")

    mode = "a" if (args.resume and out_path.exists()) else "w"

    B = max(1, args.batch)

    with out_path.open(mode, encoding="utf-8") as fout:
        for i in tqdm.trange(0, len(img_paths), B):
            chunk = img_paths[i:i + B]

            # simpan path relatif terhadap cwd biar konsisten
            rel_list = []
            open_list = []
            for fp in chunk:
                rel = fp.as_posix()  # contoh: data/cleaned_images/abc.jpg
                if rel in done:
                    continue
                rel_list.append(rel)
                open_list.append(fp)

            if not open_list:
                continue

            # load images (skip rusak)
            imgs = []
            kept_rel = []
            for rel, fp in zip(rel_list, open_list):
                try:
                    imgs.append(Image.open(fp).convert("RGB"))
                    kept_rel.append(rel)
                except Exception:
                    continue

            if not imgs:
                continue

            inputs = processor(
                images=imgs,
                text=[args.prompt] * len(imgs),
                return_tensors="pt",
                padding=True
            ).to(device)

            with torch.no_grad():
                ids = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.5,
                )

            caps = processor.batch_decode(ids, skip_special_tokens=True)

            for rel, c in zip(kept_rel, caps):
                c = postprocess(c)
                fout.write(json.dumps({"image_path": rel, "caption_en": c}, ensure_ascii=False) + "\n")

    print(f"[DONE] → {out_path}")


if __name__ == "__main__":
    main()
