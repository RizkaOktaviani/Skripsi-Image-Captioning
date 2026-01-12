import json
from pathlib import Path
import re
import string


def clean_sentence(text: str) -> str:
    t = text.strip()
    if not t:
        return ""

    # ====== 0. kompres karakter berulang (aaaaa -> aa) ======
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)

    # ====== 1. remove repeated WORD looping (case + punct aware) ======
    raw_words = t.split()
    cleaned_words = []
    prev_norm = None

    for w in raw_words:
        norm = w.strip(string.punctuation).lower()
        if not norm:
            continue
        if norm == prev_norm:
            # skip kata yang sama persis seperti sebelumnya
            continue
        cleaned_words.append(w)
        prev_norm = norm

    if not cleaned_words:
        return ""

    t = " ".join(cleaned_words)

    # ====== 2. FORCE truncate after first punctuation (., !, ?) ======
    end_positions = [t.find("."), t.find("!"), t.find("?")]
    end_positions = [p for p in end_positions if p != -1]
    if end_positions:
        end = min(end_positions)
        t = t[:end + 1]

    # ====== 3. Limit MAX words ======
    MAX_WORDS = 15
    words = t.split()
    if len(words) > MAX_WORDS:
        words = words[:MAX_WORDS]
        t = " ".join(words)

    # ====== 4. remove trailing filler like "di", "ke", "dan", dst (dengan/ tanpa tanda baca) ======
    STOP_LAST = {"di", "ke", "dan", "yang", "dengan", "untuk", "k", "po", "ah", "aa"}

    words = t.split()
    while words:
        last = words[-1].strip(string.punctuation).lower()
        if last in STOP_LAST:
            words.pop()
        else:
            break

    if not words:
        return ""

    return " ".join(words).strip()


def main():
    inp = Path("data/labels/captions_id_test_qlora_raw.jsonl")
    out = Path("data/labels/captions_id_test_qlora_clean.jsonl")

    fout = out.open("w", encoding="utf-8")

    total = 0
    for line in inp.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)

        cap = obj["caption_id_qlora"]
        obj["caption_id_qlora"] = clean_sentence(cap)

        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        total += 1

    fout.close()
    print("CLEAN DONE! Total:", total)
    print("Saved:", out)


if __name__ == "__main__":
    main()
