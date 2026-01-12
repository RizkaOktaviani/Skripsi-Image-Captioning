# scripts/marinmt_tes.py
import os, json, re, argparse
from pathlib import Path
import torch
from transformers import MarianTokenizer, MarianMTModel
from tqdm import tqdm
from difflib import SequenceMatcher

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HOME", r"E:\hf_cache")


def args_build():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default="data/labels/captions_en_qlora_test8020_final.jsonl")
    ap.add_argument("--output", default="data/labels/captions_id_qlora_test8020.jsonl")
    ap.add_argument("--model_name", default="Helsinki-NLP/opus-mt-en-id")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--src_field", default="caption_en_qlora")
    return ap.parse_args()


EN_STOP = re.compile(
    r"\b(the|a|an|in|on|with|and|to|from|of|for|by|at|into|onto|over|under|while)\b",
    re.I,
)
ID_STOP = re.compile(
    r"\b(yang|di|ke|dengan|dan|atau|untuk|pada|dalam|oleh|para|sebuah|seekor)\b",
    re.I,
)
BAD_META = re.compile(
    r"(stock photo|clip art|image|download|copyright|vector|banner|template)",
    re.I,
)

# Post-processing rules (EN dan ID)
FUNC_MAP = {
    # English → basic Indo
    r"\bthe\b": "",
    r"\ba\b": "sebuah",
    r"\ban\b": "sebuah",
    r"\bin\b": "di",
    r"\bon\b": "di atas",
    r"\bwith\b": "dengan",
    r"\band\b": "dan",
    r"\bto\b": "ke",
    r"\bfrom\b": "dari",
    r"\bof\b": "dari",
    r"\bfor\b": "untuk",
    r"\bby\b": "oleh",
    r"\bat\b": "di",
    r"\binto\b": "ke dalam",
    r"\bonto\b": "ke atas",
    r"\bover\b": "di atas",
    r"\bunder\b": "di bawah",
    r"\bwhile\b": "saat",

    # English words we masih temukan di output
    r"\bflight\b": "terbang",
    r"\bbranch\b": "batang",

    # --- Fix khusus output Indo ---
    # kasus aneh: "flamingo di flamingo"
    r"\bflamingo di flamingo\b": "flamingo terbang",

    # cabang → batang
    r"\bcabang\b": "batang",
    r"\bdi cabang\b": "di batang",

    # beberapa bentuk "in flight" yang umum
    r"\bdalam penerbangan\b": "terbang",
    r"\bdi penerbangan\b": "terbang",
    r"\bsedang terbang\b": "terbang",  # rapikan frasa
}

FUNC_PATTERNS = [(re.compile(k, re.I), v) for k, v in FUNC_MAP.items()]


def clean(s: str) -> str:
    s = re.sub(r"\[[^\]]+\]", "", s.strip())
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)

    # --- Hapus tanda "-" paling akhir ---
    s = re.sub(r"-\s*$", "", s).strip()         # "-   " → ""
    s = re.sub(r"-\s*\.$", ".", s).strip()      # "-." atau "- ." → "."

    return s.strip()



def looks_en(s: str) -> bool:
    return bool(EN_STOP.search(s)) and not bool(ID_STOP.search(s))


def too_similar(a: str, b: str, thr: float = 0.78) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= thr


def force_id(s: str) -> str:
    # jalankan semua pattern post-processing
    for pat, rep in FUNC_PATTERNS:
        s = pat.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()


def translate_batch(tok, model, device, texts):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=80,
            num_beams=6,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return [clean(x) for x in tok.batch_decode(gen, skip_special_tokens=True)]


def main():
    args = args_build()
    src, dst = Path(args.input), Path(args.output)
    assert src.exists(), f"Input not found: {src}"
    total = sum(1 for _ in src.open(encoding="utf-8"))
    print(f"[INFO] rows: {total}")

    print("[INFO] load Marian…")
    tok = MarianTokenizer.from_pretrained(args.model_name)
    model = MarianMTModel.from_pretrained(args.model_name, use_safetensors=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"[INFO] device: {device}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("", encoding="utf-8")

    buf_en, buf_meta = [], []
    B = max(1, args.batch_size)

    with src.open(encoding="utf-8") as fin:
        for line in tqdm(fin, total=total, desc="Translate EN→ID"):
            o = json.loads(line)
            en = (
                o.get(args.src_field)
                or o.get("caption")
                or o.get("caption_en")
                or ""
            )
            if not en:
                continue

            buf_en.append(en)
            buf_meta.append(o["image_path"])

            if len(buf_en) >= B:
                outs = translate_batch(tok, model, device, buf_en)
                with dst.open("a", encoding="utf-8") as f:
                    for img, en_cap, id_cap in zip(buf_meta, buf_en, outs):
                        id_cap = clean(id_cap)
                        if BAD_META.search(id_cap):
                            id_cap = BAD_META.sub("", id_cap).strip()

                        # SELALU post-process pakai force_id
                        id_cap = force_id(id_cap)

                        f.write(
                            json.dumps(
                                {"image_path": img, "caption_id": id_cap},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                buf_en.clear()
                buf_meta.clear()

    # sisa buffer terakhir
    if buf_en:
        outs = translate_batch(tok, model, device, buf_en)
        with dst.open("a", encoding="utf-8") as f:
            for img, en_cap, id_cap in zip(buf_meta, buf_en, outs):
                id_cap = clean(id_cap)
                if BAD_META.search(id_cap):
                    id_cap = BAD_META.sub("", id_cap).strip()

                id_cap = force_id(id_cap)

                f.write(
                    json.dumps(
                        {"image_path": img, "caption_id": id_cap},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(f"[DONE] saved → {dst}")


if __name__ == "__main__":
    main()
