# scripts/infer_blip2_id_qlora.py
import os, json, argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
import tqdm

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_image(path: Path):
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/splits/test.txt",
                    help="list gambar (satu path per baris)")
    ap.add_argument("--model_id", default="Salesforce/blip2-opt-2.7b",
                    help="base BLIP-2, sama seperti waktu training")
    ap.add_argument("--lora_dir", required=True,
                    help="folder checkpoint LoRA, mis: models/blip2_id_qlora/best_epoch04")
    ap.add_argument("--out", default="eval_out_id/preds.json",
                    help="output preds JSON untuk evaluasi")
    ap.add_argument("--prompt", default="Deskripsikan gambar dalam Bahasa Indonesia.")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # --- load processor + base model 4bit ---
    print(f"[LOAD] Processor & base model: {args.model_id}")
    processor = Blip2Processor.from_pretrained(args.model_id)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base_model = Blip2ForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        device_map="auto" if device.type == "cuda" else None,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )

    print(f"[LOAD] LoRA adapter dari: {args.lora_dir}")
    model = PeftModel.from_pretrained(base_model, args.lora_dir)
    model.eval()

    # --- baca list gambar ---
    split_path = Path(args.split)
    assert split_path.exists(), f"Split file tidak ditemukan: {split_path}"
    with split_path.open(encoding="utf-8") as f:
        paths = [ln.strip() for ln in f if ln.strip()]

    print(f"[DATA] total gambar test: {len(paths)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds = []
    skipped = 0

    B = args.batch
    for i in tqdm.trange(0, len(paths), B, desc="Infer ID"):
        chunk = paths[i:i + B]
        images = []
        image_ids = []

        for rel in chunk:
            rel_norm = rel.replace("\\", "/")
            fp = Path(rel_norm)  # path di test.txt sudah relatif dari root project
            img = load_image(fp)
            if img is None:
                skipped += 1
                continue
            images.append(img)
            # image_id HARUS sama format dengan ground truth: pakai nama file saja
            image_ids.append(Path(rel_norm).name)

        if not images:
            continue

        inputs = processor(
            images=images,
            text=[args.prompt] * len(images),
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                num_beams=3,
                do_sample=False,
            )

        caps = processor.batch_decode(gen_ids, skip_special_tokens=True)
        for img_id, cap in zip(image_ids, caps):
            preds.append({
                "image_id": img_id,
                "caption": cap.strip()
            })

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)

    print(f"[DONE] saved {len(preds)} preds → {out_path}")
    print(f"[INFO] skipped (gagal buka gambar): {skipped}")


if __name__ == "__main__":
    main()
