# -*- coding: utf-8 -*-
"""
Bersihkan caption_en_qlora supaya rapi dibaca manusia.

Input  : data/labels/captions_en_qlora_test801010.jsonl
Output : data/labels/captions_en_qlora_test801010_final.jsonl

Setiap baris output:
  {"image_path": "...", "caption_en_qlora": "caption yang sudah dibersihkan"}

Rule:
- buang "photo by ...", "courtesy of ...", dsb
- kalau ada " - " -> ambil bagian sebelum " - "
- hapus frasa "in the background" (dan variasi)
- ambil hanya bagian sebelum koma pertama
- ambil kalimat pertama
- batasi MAX_WORDS kata
- kapital awal, tambah titik
"""

import json
from pathlib import Path

IN_FILE = Path("data/labels/captions_en_qlora_test801010.jsonl")
OUT_FILE = Path("data/labels/captions_en_qlora_test801010_final.jsonl")

MAX_WORDS = 20  # ubah kalau mau lebih pendek/panjang


# ---------- helper cleaning functions ----------

def strip_after_phrases(text: str) -> str:
    """
    Hapus bagian setelah frasa 'photo by', 'courtesy of', dll.
    Sekalian potong di ' - ' kalau ada.
    """
    t = text.strip()
    low = t.lower()
    cut = len(t)

    phrases = [
        " photo by ",
        " photograph by ",
        " photo courtesy of ",
        " image courtesy of ",
        " courtesy of ",
        " credit:",
        " credits:",
        " via getty images",
    ]

    # potong di frasa-frasa ini
    for ph in phrases:
        idx = low.find(ph)
        if idx != -1 and idx < cut:
            cut = idx

    if cut < len(t):
        t = t[:cut].strip()
        low = t.lower()

    # kalau masih ada ' - ' (misalnya "in africa - photo by ...")
    # ambil bagian sebelum ' - '
    if " - " in t:
        t = t.split(" - ")[0].strip()

    return t.strip()


def clean_background_phrases(text: str) -> str:
    """
    Hilangkan frasa 'in the background' dan variasinya.
    Dipanggil berulang sampai tidak ada pattern lagi.
    """
    out = text.strip()
    patterns = [
        " in the background",
        " with trees in the background",
        " with grass in the background",
        " with bushes in the background",
        " with buildings in the background",
        " in the background of the",
        " background in the",
    ]

    changed = True
    while changed:
        changed = False
        low = out.lower()
        for p in patterns:
            idx = low.find(p)
            if idx != -1:
                out = out[:idx].strip()
                changed = True
                break  # ulangi dari awal dengan string baru

    return out.strip()


def first_sentence(text: str) -> str:
    """Ambil kalimat pertama (sampai titik pertama)."""
    t = text.strip()
    idx = t.find(".")
    if idx != -1:
        t = t[:idx]
    return t.strip()


def limit_words(text: str, max_words: int = MAX_WORDS) -> str:
    """Batasi jumlah kata."""
    words = text.split()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words).strip()


def beautify_sentence(text: str) -> str:
    """Kapital huruf pertama + pastikan ada titik di akhir."""
    t = text.strip()
    if not t:
        return t
    t = t[0].upper() + t[1:]
    if t[-1] not in ".!?":
        t += "."
    return t


def clean_caption_en(text: str) -> str:
    """Pipeline cleaning lengkap sesuai rule yang kamu minta."""
    if not text:
        return text

    t = text.strip()

    # 1) buang embel 'photo by...', 'courtesy...', dan potong di ' - '
    t = strip_after_phrases(t)

    # 2) hapus frasa 'in the background' dan variasi
    t = clean_background_phrases(t)

    # 3) Ambil hanya bagian sebelum koma pertama
    parts = [p.strip() for p in t.split(",") if p.strip()]
    if parts:
        t = parts[0]
    else:
        t = ""

    # 4) Ambil kalimat pertama kalau ada titik
    t = first_sentence(t)

    # 5) Batasi jumlah kata
    t = limit_words(t, MAX_WORDS)

    # 6) Rapikan kapital & titik
    t = beautify_sentence(t)

    return t


# ---------- main loop ----------

def main():
    print(f"[INFO] input  : {IN_FILE}")
    print(f"[INFO] output : {OUT_FILE}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    n_in = 0
    n_out = 0

    with IN_FILE.open("r", encoding="utf-8") as fin, \
         OUT_FILE.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1

            obj = json.loads(line)
            cap = obj.get("caption_en_qlora", "")
            clean = clean_caption_en(cap)

            # hanya simpan image_path + caption_en_qlora (versi bersih)
            new_obj = {
                "image_path": obj.get("image_path"),
                "caption_en_qlora": clean,
            }
            fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"[DONE] dibaca : {n_in} baris, ditulis : {n_out} baris")
    print(f"[DONE] hasil rapi di: {OUT_FILE}")


if __name__ == "__main__":
    main()
