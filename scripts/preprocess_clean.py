import os, hashlib
from pathlib import Path
from PIL import Image
from tqdm import tqdm

SRC = Path("data/animals")          # sumber (berfolder per kelas)
DST = Path("data/cleaned_images")   # output flat
SIZE = (384, 384)

DST.mkdir(parents=True, exist_ok=True)

def md5(p: Path):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

seen = set(); kept = dup = bad = 0
for p in tqdm(list(SRC.rglob("*"))):
    if not p.is_file() or p.suffix.lower() not in [".jpg",".jpeg",".png",".webp"]:
        continue
    try:
        Image.open(p).verify()  # cek rusak
    except Exception:
        bad += 1; continue
    h = md5(p)
    if h in seen:
        dup += 1; continue
    seen.add(h)
    # simpan seragam
    with Image.open(p).convert("RGB") as im:
        im = im.resize(SIZE)
        im.save(DST/f"{h}.jpg", "JPEG", quality=95)
    kept += 1

print(f"Kept: {kept} | Duplikat: {dup} | Rusak: {bad} | Out: {DST.resolve()}")
