# scripts/marian_translate_en_id.py
import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HOME", r"E:\hf_cache")  # opsional: cache di E

import json
import re
from pathlib import Path
import torch
from transformers import MarianTokenizer, MarianMTModel
from tqdm import tqdm
from difflib import SequenceMatcher

SRC = Path("data/labels/captions_en.final.jsonl")
DST = Path("data/labels/captions_id.jsonl")

assert SRC.exists(), f"Input not found: {SRC}"
total = sum(1 for _ in SRC.open(encoding="utf-8"))
print(f"[INFO] rows in SRC: {total}")

# ---- load model ----
model_name = "Helsinki-NLP/opus-mt-en-id"
print("[INFO] loading tokenizer/model…")
tok = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name).to(
    "cuda" if torch.cuda.is_available() else "cpu"
).eval()
device = next(model.parameters()).device
print(f"[INFO] device: {device}")

# ---- helpers ----
EN_STOP = re.compile(r"\b(the|a|an|in|on|with|and|to|from|of|for|by|at|into|onto|over|under|while)\b", re.I)
ID_STOP = re.compile(r"\b(yang|di|ke|dengan|dan|atau|untuk|pada|dalam|oleh|para|sebuah|seekor)\b", re.I)
BAD_META = re.compile(r"(stock photo|clip art|image|download|copyright|vector|banner|template)", re.I)

# kamus pengganti “kata fungsi” Inggris → Indonesia (aman dipakai setelah terjemah)
FUNC_MAP = {
    r"\bthe\b": "", r"\ba\b": "sebuah", r"\ban\b": "sebuah",
    r"\bin\b": "di", r"\bon\b": "di atas", r"\bwith\b": "dengan",
    r"\band\b": "dan", r"\bto\b": "ke", r"\bfrom\b": "dari",
    r"\bof\b": "dari", r"\bfor\b": "untuk", r"\bby\b": "oleh",
    r"\bat\b": "di", r"\binto\b": "ke dalam", r"\bonto\b": "ke atas",
    r"\bover\b": "di atas", r"\bunder\b": "di bawah", r"\bwhile\b": "saat"
}
FUNC_PATTERNS = [(re.compile(k, re.I), v) for k, v in FUNC_MAP.items()]

# kamus dasar beberapa kata umum yg sering “lolos” (hanya dipakai jika masih Inggris kuat)
LEXICON = {
    "girl": "gadis", "boy": "anak laki-laki", "man": "pria", "woman": "wanita",
    "dog": "anjing", "cat": "kucing", "bird": "burung", "bear": "beruang",
    "cow": "sapi", "horse": "kuda", "sheep": "domba", "goat": "kambing",
    "pig": "babi", "mouse": "tikus", "duck": "bebek", "chicken": "ayam",
    "tree": "pohon", "flower": "bunga", "grass": "rumput", "snow": "salju",
    "water": "air", "sand": "pasir", "sky": "langit", "road": "jalan",
    "beach": "pantai", "forest": "hutan", "river": "sungai", "mountain": "gunung"
}
LEX_PATTERNS = [(re.compile(rf"\b{re.escape(en)}\b", re.I), id_) for en, id_ in LEXICON.items()]

def clean_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\[[^\]]+\]", "", s)      # hapus [ ... ]
    s = re.sub(r"\s+", " ", s)            # rapikan spasi
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)
    return s.strip()

def looks_english(s: str) -> bool:
    # masih ada stopword Inggris dan hampir tidak ada token Indonesia
    return bool(EN_STOP.search(s)) and not bool(ID_STOP.search(s))

def too_similar(en: str, id_: str, thr: float = 0.78) -> bool:
    return SequenceMatcher(None, en.lower(), id_.lower()).ratio() >= thr

def force_indonesian(s: str) -> str:
    out = s
    # ganti kata fungsi Inggris → Indonesia
    for pat, rep in FUNC_PATTERNS:
        out = pat.sub(rep, out)
    # rapikan spasi ganda yg mungkin muncul
    out = re.sub(r"\s+", " ", out).strip()
    return out

def lexicon_push(s: str) -> str:
    out = s
    for pat, rep in LEX_PATTERNS:
        out = pat.sub(rep, out)
    out = re.sub(r"\s+", " ", out).strip()
    return out

def translate_batch(en_texts):
    enc = tok(en_texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=80,
            num_beams=6,
            early_stopping=True,
            no_repeat_ngram_size=3
        )
    outs = tok.batch_decode(gen, skip_special_tokens=True)
    return [clean_text(o) for o in outs]

# output baru (overwrite)
DST.write_text("", encoding="utf-8")

BATCH = 64
buf_en = []
buf_meta = []   # simpan (image_path, caption_en) paralel

with SRC.open(encoding="utf-8") as fin:
    for line in tqdm(fin, total=total, desc="Translating (force-ID)"):
        o = json.loads(line)
        buf_en.append(o["caption_en"])
        buf_meta.append(o["image_path"])
        if len(buf_en) >= BATCH:
            outs = translate_batch(buf_en)
            with DST.open("a", encoding="utf-8") as f:
                for img, en_cap, id_cap in zip(buf_meta, buf_en, outs):
                    id_cap = clean_text(id_cap)

                    # tahap 1: bersihkan/meta
                    if BAD_META.search(id_cap):
                        id_cap = BAD_META.sub("", id_cap).strip()

                    # tahap 2: paksa Indonesia (kata fungsi)
                    if looks_english(id_cap):
                        id_cap = force_indonesian(id_cap)

                    # tahap 3: kalau masih Inggris kuat → dorong dengan leksikon
                    if looks_english(id_cap) or too_similar(en_cap, id_cap):
                        id_cap = lexicon_push(id_cap)

                    # tahap 4: masih sangat mirip? re-translate sekali lagi (lebih ketat)
                    if too_similar(en_cap, id_cap):
                        outs2 = translate_batch([en_cap])
                        id_cap2 = clean_text(outs2[0])
                        if looks_english(id_cap2):
                            id_cap2 = force_indonesian(id_cap2)
                            id_cap2 = lexicon_push(id_cap2)
                        # pilih yang lebih “Indonesia” (lebih sedikit stopword EN / lebih beda dari EN)
                        score_old = (EN_STOP.findall(id_cap).__len__(), SequenceMatcher(None, en_cap.lower(), id_cap.lower()).ratio())
                        score_new = (EN_STOP.findall(id_cap2).__len__(), SequenceMatcher(None, en_cap.lower(), id_cap2.lower()).ratio())
                        id_cap = id_cap2 if score_new < score_old else id_cap

                    f.write(json.dumps({"image_path": img, "caption_id": id_cap}, ensure_ascii=False) + "\n")

            buf_en.clear()
            buf_meta.clear()

# sisa buffer
if buf_en:
    outs = translate_batch(buf_en)
    with DST.open("a", encoding="utf-8") as f:
        for img, en_cap, id_cap in zip(buf_meta, buf_en, outs):
            id_cap = clean_text(id_cap)
            if BAD_META.search(id_cap):
                id_cap = BAD_META.sub("", id_cap).strip()
            if looks_english(id_cap):
                id_cap = force_indonesian(id_cap)
            if looks_english(id_cap) or too_similar(en_cap, id_cap):
                id_cap = lexicon_push(id_cap)
            if too_similar(en_cap, id_cap):
                outs2 = translate_batch([en_cap])
                id_cap2 = clean_text(outs2[0])
                if looks_english(id_cap2):
                    id_cap2 = force_indonesian(id_cap2)
                    id_cap2 = lexicon_push(id_cap2)
                score_old = (EN_STOP.findall(id_cap).__len__(), SequenceMatcher(None, en_cap.lower(), id_cap.lower()).ratio())
                score_new = (EN_STOP.findall(id_cap2).__len__(), SequenceMatcher(None, en_cap.lower(), id_cap2.lower()).ratio())
                id_cap = id_cap2 if score_new < score_old else id_cap
            f.write(json.dumps({"image_path": img, "caption_id": id_cap}, ensure_ascii=False) + "\n")

print(f"[DONE] saved → {DST}")
