# scripts/merge_with_accepted.py
import json, pathlib
CLEAN = pathlib.Path("data/labels/captions_en.clean.jsonl")
ACPT  = pathlib.Path("data/labels/captions_en.review.accepted.jsonl")
OUT   = pathlib.Path("data/labels/captions_en.final.jsonl")
seen=set(); n=0
with OUT.open("w", encoding="utf-8") as w:
    for fp in (CLEAN, ACPT):
        if not fp.exists(): continue
        for line in fp.open(encoding="utf-8"):
            o=json.loads(line); p=o["image_path"]; c=(o.get("caption_en") or "").strip()
            if not c or p in seen: continue
            seen.add(p); n+=1
            w.write(json.dumps({"image_path": p, "caption_en": c}, ensure_ascii=False)+"\n")
print(f"✅ merged {n} → {OUT}")
