# scripts/accept_review_clean.py
import json, pathlib
INP = pathlib.Path("data/labels/captions_en.review.jsonl")
OUT = pathlib.Path("data/labels/captions_en.review.accepted.jsonl")
kept = 0
with INP.open(encoding="utf-8") as f, OUT.open("w", encoding="utf-8") as g:
    for line in f:
        o = json.loads(line)
        cap = (o.get("clean") or "").strip()
        if not cap: continue
        g.write(json.dumps({"image_path": o["image_path"], "caption_en": cap}, ensure_ascii=False) + "\n")
        kept += 1
print(f"✅ accepted={kept} → {OUT}")
