# scripts/make_test_gt_bilingual.py
import json
import os

IMG_LIST = "data/splits/test.txt"
CAPTION_FILE = "data/labels/captions_bilingual_test.jsonl"
OUT_ID = "data/labels/test_gt_id_bilingual.json"
OUT_EN = "data/labels/test_gt_en_bilingual.json"

print("[INFO] Loading bilingual caption file...")

caps = []
with open(CAPTION_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        caps.append(json.loads(line))

print(f"[INFO] Loaded {len(caps)} bilingual captions")

# bikin dict: nama file -> (caption_en, caption_id)
cap_dict = {
    os.path.basename(c["image_path"]): (c["caption_en"], c["caption_id"])
    for c in caps
}


print("[INFO] Reading test.txt...")
with open(IMG_LIST, "r", encoding="utf-8") as f:
    paths = [x.strip() for x in f.readlines()]

gt_id = []
gt_en = []
missed = 0

for p in paths:
    fname = os.path.basename(p)  # ambil cuma nama file .jpg
    if fname in cap_dict:
        cap_en, cap_id = cap_dict[fname]
        gt_id.append({"image_id": fname, "caption": cap_id})
        gt_en.append({"image_id": fname, "caption": cap_en})
    else:
        missed += 1

os.makedirs(os.path.dirname(OUT_ID), exist_ok=True)

with open(OUT_ID, "w", encoding="utf-8") as f:
    json.dump(gt_id, f, indent=2, ensure_ascii=False)

with open(OUT_EN, "w", encoding="utf-8") as f:
    json.dump(gt_en, f, indent=2, ensure_ascii=False)

print(f"[DONE] Saved {len(gt_id)} items -> {OUT_ID}")
print(f"[DONE] Saved {len(gt_en)} items -> {OUT_EN}")
print(f"[INFO] Missing: {missed}")
