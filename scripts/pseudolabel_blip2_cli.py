# --- PSEUDO-LABEL FLEX (CLI) ---
import os, json, argparse, re
from pathlib import Path
from PIL import Image
import torch, tqdm
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig

# Cache HF (opsional)
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

def postprocess(txt: str) -> str:
    s = txt.strip()

    # ubah pola "noun - desc" -> "desc of noun"
    s = re.sub(r"^(.+?)\s*[-–]\s*(.+)$", r"\2 of \1", s)

    # hilangkan dash tersisa
    s = s.replace(" - ", " ").replace("–", " ").replace("-", " ")

    # deduplicate kata berurutan + rapikan spasi & tanda baca
    words = s.split()
    cleaned, last, dup = [], None, 0
    for w in words:
        if w == last: dup += 1
        else: dup = 0
        if dup < 2: cleaned.append(w)
        last = w
    s = " ".join(cleaned)
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()

def load_list(p: Path) -> list[str]:
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="Path list gambar (contoh: data/splits/test.txt)")
    ap.add_argument("--images_root", default="", help="Root folder gambar jika path di list relatif (contoh: data)")
    ap.add_argument("--model_id", default="Salesforce/blip2-flan-t5-xl")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--prompt", default="Generate a short, descriptive caption.")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--out", default="", help="Output JSONL. Kosongkan untuk auto: data/labels/captions_en_<splitname>.jsonl")
    ap.add_argument("--resume", action="store_true", help="Lanjutkan (skip yang sudah ada di output)")
    args = ap.parse_args()

    split_path = Path(args.split)
    split_name = split_path.stem.lower()   # train / val / test / dsb

    out_path = Path(args.out) if args.out else Path(f"data/labels/captions_en_{split_name}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Model 8-bit (hemat VRAM)
    bnb = BitsAndBytesConfig(load_in_8bit=True)
    processor = Blip2Processor.from_pretrained(args.model_id)
    model = Blip2ForConditionalGeneration.from_pretrained(
        args.model_id, quantization_config=bnb, device_map="auto", low_cpu_mem_usage=True
    ).eval()
    device = next(model.parameters()).device

    # Siapkan daftar gambar
    paths = load_list(split_path)
    images_root = Path(args.images_root) if args.images_root else None

    # Resume-friendly: kumpulkan yang sudah ada
    done = set()
    if args.resume and out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["image_path"])
                except:
                    pass

    mode = "a" if (args.resume and out_path.exists()) else "w"

    with out_path.open(mode, encoding="utf-8") as fout:
        B = max(args.batch, 1)
        for i in tqdm.trange(0, len(paths), B):
            chunk_rel = paths[i:i+B]
            # Buat path absolut (kalau perlu) untuk buka gambar,
            # tapi simpan 'image_path' sama persis seperti di list (chunk_rel)
            open_paths = []
            to_keep_rel = []
            for rel in chunk_rel:
                rel_norm = rel.replace("\\", "/")
                if rel_norm in done:
                    continue
                fp = (images_root / rel) if images_root else Path(rel)
                open_paths.append(fp)
                to_keep_rel.append(rel_norm)

            if not open_paths:
                continue

            # Load gambar (skip yang gagal)
            imgs = []
            kept_rel = []
            for rel_norm, fp in zip(to_keep_rel, open_paths):
                try:
                    imgs.append(Image.open(fp).convert("RGB"))
                    kept_rel.append(rel_norm)
                except Exception:
                    # skip file rusak / tidak ada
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
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True, top_p=0.9, temperature=0.7,
                    repetition_penalty=1.8,
                )

            caps = processor.batch_decode(ids, skip_special_tokens=True)
            for p_rel, c in zip(kept_rel, caps):
                c = postprocess(c)
                # simpan persis path dari list split (biar konsisten)
                fout.write(json.dumps({"image_path": p_rel, "caption_en": c}, ensure_ascii=False) + "\n")

    print(f"Done → {out_path}")

if __name__ == "__main__":
    main()
