# scripts/merge_bilingual_final.py
import json
from pathlib import Path

EN  = Path("data/labels/caption_en_full.jsonl")   # EN bersih (sumber BLIP-2)
ID  = Path("data/labels/captions_id_full.jsonl")         # hasil Marian terbaru (ID)
OUT = Path("data/labels/captions_bilingual_full.jsonl")  # output

assert EN.exists() and ID.exists(), "EN/ID input tidak ditemukan."

# map EN by image_path
en_map = {}
with EN.open(encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        en_map[o["image_path"]] = o["caption_en"]

# tulis bilingual
OUT.write_text("", encoding="utf-8")
matched = 0; missed = 0
with ID.open(encoding="utf-8") as f, OUT.open("a", encoding="utf-8") as g:
    for line in f:
        o = json.loads(line)
        p = o["image_path"]; cap_id = o["caption_id"].strip()
        cap_en = en_map.get(p)
        if not cap_en:
            missed += 1; continue
        g.write(json.dumps({"image_path": p, "caption_en": cap_en, "caption_id": cap_id}, ensure_ascii=False) + "\n")
        matched += 1

print(f"✅ saved → {OUT} | matched={matched}, missed_from_EN={missed}")
