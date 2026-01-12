# scripts/clean_captions.py
import json, re, pathlib

SRC = pathlib.Path("data/labels/captions_en.jsonl")
OUT_CLEAN   = pathlib.Path("data/labels/captions_en.clean.jsonl")
OUT_REVIEW  = pathlib.Path("data/labels/captions_en.review.jsonl")
OUT_MISSING = pathlib.Path("data/labels/captions_en.missing.jsonl")

NONVISUAL = (
    r"(stock photo|stock image|picture|clip art|wallpaper|download|copyright|"
    r"free|template|vector|background|abstract|banner|copy space|placeholder|"
    r"nature|conservation|editorial|commercial use|royalty|"
    r"species|genus|family|order|taxonomy|scientific name)"
)

# frasa setelah '-' yang masih deskriptif (biarkan)
OK_AFTER_DASH_START = tuple([
    "in","on","at","with","near","by","under","over","while","during",
    "inside","outside","behind","beside","above","below"
])

def normalize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)
    s = re.sub(r"[^A-Za-z0-9\s.,!?'\-]", "", s)  # buang simbol aneh
    return s

def clean_caption(cap: str):
    """return (clean_caption_or_None, reasons:list[str], original_text)"""
    original = cap or ""
    cap = normalize(original)

    reasons = []

    # ambil kalimat pertama jika ada gabungan panjang
    m = re.match(r"(.+?[.!?])(\s|$)", cap)
    if m:
        first = m.group(1)
        if len(first) <= len(cap) - 2:
            cap = first
            reasons.append("trim_after_sentence1")

    # jika mengandung kata non-visual → potong di '-' pertama (kalau ada)
    if re.search(NONVISUAL, cap, flags=re.I) and "-" in cap:
        cap = cap.split("-")[0].strip()
        reasons.append("cut_after_dash_nonvisual")

    # jika ada '-' dan bagian setelahnya bukan preposisi deskriptif → potong
    if "-" in cap:
        parts = [p.strip() for p in cap.split("-")]
        if len(parts) >= 2:
            after = parts[1].lower()
            if not after.startswith(OK_AFTER_DASH_START) and not re.search(r"\b(in|on|at)\b", after):
                cap = parts[0]
                reasons.append("cut_after_dash_generic")

    # singkirkan caption kosong/pendek
    if len(cap.split()) < 3:
        return None, ["too_short"] + reasons, original

    return cap, reasons, original

kept = dropped = flagged = 0
seen_paths = set()  # dedup per image_path agar 1 gambar = 1 baris
with SRC.open(encoding="utf-8") as fin, \
     OUT_CLEAN.open("w", encoding="utf-8") as fclean, \
     OUT_REVIEW.open("w", encoding="utf-8") as frev, \
     OUT_MISSING.open("w", encoding="utf-8") as fmiss:

    for ln, line in enumerate(fin, 1):
        try:
            o = json.loads(line)
        except Exception:
            # kalau baris rusak, catat sebagai missing
            fmiss.write(json.dumps({"image_path": f"<line:{ln}>", "caption_en": "", "why": ["json_error"]}, ensure_ascii=False) + "\n")
            dropped += 1
            continue

        path = o.get("image_path")
        raw  = (o.get("caption_en") or "").strip()

        # skip duplikat path
        if path in seen_paths:
            continue
        seen_paths.add(path)

        clean, reasons, orig = clean_caption(raw)
        if clean is None:
            # tidak ada caption valid → tulis ke MISSING
            fmiss.write(json.dumps({"image_path": path, "caption_en": "", "orig": orig, "why": reasons}, ensure_ascii=False) + "\n")
            dropped += 1
            continue

        # tulis ke CLEAN
        fclean.write(json.dumps({"image_path": path, "caption_en": clean}, ensure_ascii=False) + "\n")
        kept += 1

        # kasus yang patut diintip → tulis juga ke REVIEW
        if any(r in ("cut_after_dash_nonvisual","cut_after_dash_generic","trim_after_sentence1") for r in (reasons or [])):
            frev.write(json.dumps(
                {"image_path": path, "orig": orig, "clean": clean, "why": reasons},
                ensure_ascii=False
            ) + "\n")
            flagged += 1

print(f"kept={kept}, missing={dropped}, flagged_for_review={flagged}")
print(f"saved → {OUT_CLEAN} (clean), {OUT_REVIEW} (review), {OUT_MISSING} (missing)")
