# --- PSEUDO-LABEL CEPAT (BATCH) ---
import os, json
from pathlib import Path
from PIL import Image
import torch, tqdm
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BitsAndBytesConfig

# simpan cache di E:
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

# model relatif aman di 12GB; kalau masih berat => ganti ke "Salesforce/blip2-flan-t5-large"
MODEL_ID = "Salesforce/blip2-flan-t5-xl"

# 8-bit quantization + auto offload (hemat VRAM)
bnb = BitsAndBytesConfig(load_in_8bit=True)
processor = Blip2Processor.from_pretrained(MODEL_ID)
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb,
    device_map="auto",
    low_cpu_mem_usage=True,
).eval()

device = next(model.parameters()).device  # tempat utama

def load_list(p): return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
paths = load_list("data/splits/train.txt") + load_list("data/splits/val.txt")

# resume-friendly
os.makedirs("data/labels", exist_ok=True)
out_path = Path("data/labels/captions_en.jsonl")
done = set()
if out_path.exists():
    for line in open(out_path, encoding="utf-8"):
        try: done.add(json.loads(line)["image_path"])
        except: pass
mode = "a" if out_path.exists() else "w"

BATCH = 6  # 4–8 biasanya aman di 12GB; naikkan kalau muat

def postprocess(txt: str) -> str:
    # kecilkan repeat sederhana (cut triplets)
    words = txt.split()
    cleaned = []
    last = None
    dup = 0
    for w in words:
        if w == last: dup += 1
        else: dup = 0
        if dup < 2: cleaned.append(w)  # maksimum dua kali beruntun
        last = w
    s = " ".join(cleaned).strip()
    return s

with open(out_path, mode, encoding="utf-8") as fout:
    for i in tqdm.trange(0, len(paths), BATCH):
        chunk = [p for p in paths[i:i+BATCH] if p not in done]
        if not chunk: continue

        images = [Image.open(p).convert("RGB") for p in chunk]
        inputs = processor(
            images=images,
            text=["Generate a short, descriptive caption."] * len(images),
            return_tensors="pt",
            padding=True
        ).to(device)

        with torch.no_grad():
            ids = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=True, top_p=0.9, temperature=0.7,
                repetition_penalty=1.8,
            )
        caps = processor.batch_decode(ids, skip_special_tokens=True)
        for p, c in zip(chunk, caps):
            c = postprocess(c)
            fout.write(json.dumps({"image_path": p, "caption_en": c}, ensure_ascii=False) + "\n")

print(f"Done → {out_path}")
