# scripts/metrics_qlora_bilingual.py
"""
Evaluasi BLIP-2 + QLoRA secara bilingual (EN & ID) dalam SATU RUN.

Alur:
- QLoRA (EN) generate caption untuk seluruh test set.
- Evaluasi EN: dibandingkan dengan GT caption_en.
- MarianMT terjemahkan caption EN → ID.
- Evaluasi ID: dibandingkan dengan GT caption_id.

Output:
- preds_en.json  : prediksi EN per image (COCO style)
- preds_id.json  : prediksi ID per image (COCO style)
- scores_summary.json :
    {
      "EN":  {"METEOR": ..., "CIDEr": ..., "BERTScore_F1": ...},
      "ID":  {"METEOR": ..., "CIDEr": ..., "BERTScore_F1": ...}
    }
- scores_summary.xlsx :
    Tabel gabungan EN & ID dalam satu sheet.
"""

import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HOME", r"E:\\hf_cache")

import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

from PIL import Image
import torch
from tqdm import tqdm

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    BitsAndBytesConfig,
    MarianTokenizer,
    MarianMTModel,
)
from peft import PeftModel

from pycocotools.coco import COCO
from pycocoevalcap.cider.cider import Cider
from nltk.translate.meteor_score import meteor_score
from bert_score import score as bert_score

import pandas as pd  # <-- UNTUK EXPORT EXCEL


# ---------------------------------------------------------
# Utils dasar
# ---------------------------------------------------------
def load_paths(list_path: Path) -> List[str]:
    return [
        ln.strip()
        for ln in list_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def build_coco_from_jsonl(
    jsonl_path: Path,
    test_list: List[str],
    caption_field: str,
    suffix: str,
) -> Path:
    """
    Bangun file COCO GT dari JSONL bilingual untuk field tertentu:
    - caption_en  (untuk EN)
    - caption_id  (untuk ID)
    Hanya ambil gambar yang ada di test_list.
    """
    test_full = {Path(p).as_posix() for p in test_list}
    test_basenames = {Path(p).name for p in test_full}

    pairs = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            img_path = o["image_path"].replace("\\", "/")
            if Path(img_path).name not in test_basenames:
                continue
            cap = o.get(caption_field, "").strip()
            if cap:
                pairs.append((img_path, cap))

    if not pairs:
        raise RuntimeError(
            f"Tidak ada (image, {caption_field}) yang cocok dengan test_list di {jsonl_path}"
        )

    images = []
    anns = []
    ann_id = 1

    for i, (img, cap) in enumerate(sorted(set(pairs)), start=1):
        images.append({"id": i, "file_name": img})
        anns.append({"id": ann_id, "image_id": i, "caption": cap})
        ann_id += 1

    coco = {
        "type": "captions",
        "images": images,
        "annotations": anns,
        "licenses": [],
        "info": {"description": f"GT {caption_field} for image captioning (test set)"},
    }

    out_coco = jsonl_path.parent / f"gt_coco_test_{suffix}.json"
    out_coco.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_coco


def strip_prompt_prefix(text: str, prompt: str) -> str:
    if not text:
        return text
    if not prompt:
        return text.strip()
    t = text.strip()
    p = prompt.strip()
    if t.lower().startswith(p.lower()):
        t = t[len(p):].lstrip(" :,-.，。")
    return t.strip()


# ---------------------------------------------------------
# Load BLIP-2 + QLoRA EN
# ---------------------------------------------------------
def load_blip2_qlora(
    lora_dir: Path,
    fallback_base_id: str = "Salesforce/blip2-opt-2.7b",
) -> Tuple[Blip2Processor, PeftModel, torch.device]:
    adapter_cfg_path = lora_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"adapter_config.json tidak ditemukan di {lora_dir}")

    with adapter_cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_model_id = cfg.get("base_model_name_or_path", fallback_base_id)
    print(f"[BASE] BLIP-2 base from adapter: {base_model_id}")
    print(f"[LoRA] adapter dir              : {lora_dir}")

    processor = Blip2Processor.from_pretrained(base_model_id)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base_model = Blip2ForConditionalGeneration.from_pretrained(
        base_model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(base_model, lora_dir)
    model.eval()

    device = next(model.parameters()).device
    print(f"[DEVICE BLIP2+QLoRA] {device}")
    return processor, model, device


def generate_captions_en(
    lora_dir: Path,
    img_paths: List[str],
    prompt: str,
    max_new_tokens: int = 30,
) -> Dict[str, str]:
    """
    Prediksi EN dengan BLIP-2 QLoRA.
    Return: {path_as_posix: caption_en_pred}
    """
    print("[MODEL] mode: QLoRA EN (BLIP2 + adapter)")
    processor, model, device = load_blip2_qlora(lora_dir)

    preds_by_path: Dict[str, str] = {}
    BATCH = 4

    for i in tqdm(range(0, len(img_paths), BATCH), desc="Inference QLoRA EN"):
        batch_paths = img_paths[i : i + BATCH]
        pil_images = []
        used_paths = []

        for p in batch_paths:
            fp = Path(p)
            try:
                img = Image.open(fp).convert("RGB")
            except Exception as e:
                print(f"[WARN] gagal buka {fp}: {e}")
                continue
            pil_images.append(img)
            used_paths.append(p)

        if not pil_images:
            continue

        texts = [prompt] * len(pil_images) if prompt else [""] * len(pil_images)

        inputs = processor(
            images=pil_images,
            text=texts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=3,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )

        caps = processor.batch_decode(out_ids, skip_special_tokens=True)
        for raw_path, cap in zip(used_paths, caps):
            path_norm = Path(raw_path).as_posix()
            preds_by_path[path_norm] = strip_prompt_prefix(cap, prompt)

    print("[DEBUG EN] contoh prediksi:")
    for k, v in list(preds_by_path.items())[:5]:
        print("  ", k, "->", repr(v))

    return preds_by_path


# ---------------------------------------------------------
# Marian MT: EN → ID
# ---------------------------------------------------------
def load_marian_en_id(model_name: str = "Helsinki-NLP/opus-mt-en-id"):
    print(f"[MT] Load MarianMT EN→ID: {model_name}")
    tok = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(
        model_name,
        use_safetensors=True,  # penting supaya tidak kena isu torch.load
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"[MT DEVICE] {device}")
    return tok, model, device


def translate_batch(tok, model, device, texts_en: List[str]) -> List[str]:
    enc = tok(
        texts_en,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=80,
            num_beams=6,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    outs = tok.batch_decode(gen, skip_special_tokens=True)
    return [o.strip() for o in outs]


def translate_preds_en_to_id(preds_en: Dict[str, str]) -> Dict[str, str]:
    """
    Prediksi ID = MarianMT(EN).
    Input: {image_path: caption_en}
    Output: {image_path: caption_id_pred}
    """
    tok, mt_model, device = load_marian_en_id()

    keys = list(preds_en.keys())
    vals = [preds_en[k] for k in keys]

    preds_id: Dict[str, str] = {}
    B = 64

    for i in tqdm(range(0, len(vals), B), desc="Translate EN→ID"):
        chunk_texts = vals[i : i + B]
        chunk_keys = keys[i : i + B]
        outs = translate_batch(tok, mt_model, device, chunk_texts)
        for k, o in zip(chunk_keys, outs):
            preds_id[k] = o

    print("[DEBUG ID] contoh prediksi (ID):")
    for k in keys[:5]:
        print("  ", k, "->", repr(preds_id.get(k, "")))

    return preds_id


# ---------------------------------------------------------
# Simpan prediksi ke format COCO
# ---------------------------------------------------------
def save_preds_for_coco(
    preds_by_path: Dict[str, str],
    coco_gt: COCO,
    out_path: Path,
):
    items = []
    for img in coco_gt.dataset["images"]:
        file_name = Path(img["file_name"]).as_posix()
        cap = preds_by_path.get(file_name, "")

        if not cap:
            base = Path(file_name).name
            for k, v in preds_by_path.items():
                if Path(k).name == base:
                    cap = v
                    break

        items.append({"image_id": img["id"], "caption": cap})

    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------
# Evaluasi METEOR, CIDEr, BERTScore
# ---------------------------------------------------------
def eval_metrics(
    coco_gt: COCO,
    preds_path: Path,
    lang: str,
    label: str,
) -> Dict[str, float]:
    """
    lang: "en" untuk EN, "id" untuk ID (BERTScore).
    """
    print(f"[EVAL {label}] loading predictions into COCO...")
    # FIX encoding: read JSON manually in UTF-8
    with open(preds_path, "r", encoding="utf-8") as f:
        pred_json = json.load(f)

    coco_res = coco_gt.loadRes(pred_json)

    img_ids = coco_gt.getImgIds()

    gts_text: Dict[int, list] = {}
    res_text: Dict[int, list] = {}

    for img_id in img_ids:
        gts = coco_gt.imgToAnns[img_id]
        gts_text[img_id] = [ann["caption"] for ann in gts]

        ann_ids = coco_res.getAnnIds(imgIds=img_id)
        res = coco_res.loadAnns(ann_ids)
        res_text[img_id] = [ann["caption"] for ann in res] if res else [""]

    scores: Dict[str, float] = {}

    # METEOR
    print(f"[EVAL {label}] METEOR (NLTK) ...")
    meteor_scores = []
    for img_id in img_ids:
        refs = gts_text[img_id]
        hyps = res_text.get(img_id, [""]) or [""]

        hyp = hyps[0]
        refs_tok = [r.split() for r in refs]
        hyp_tok = hyp.split() if hyp else []
        meteor_scores.append(meteor_score(refs_tok, hyp_tok))

    meteor_mean = sum(meteor_scores) / max(1, len(meteor_scores))
    print(f"  [{label}] METEOR: {meteor_mean:.4f}")
    scores["METEOR"] = float(meteor_mean)

    # CIDEr
    print(f"[EVAL {label}] CIDEr ...")
    cider = Cider()
    cider_score, _ = cider.compute_score(gts_text, res_text)
    if isinstance(cider_score, list):
        cider_score = sum(cider_score) / len(cider_score)
    print(f"  [{label}] CIDEr: {cider_score:.4f}")
    scores["CIDEr"] = float(cider_score)

    # BERTScore
    print(f"[EVAL {label}] BERTScore (lang={lang}) ...")
    references = [
        (gts_text[img_id][0] if gts_text[img_id] else "")
        for img_id in img_ids
    ]
    candidates = [
        (res_text[img_id][0] if res_text[img_id] else "")
        for img_id in img_ids
    ]

    P, R, F1 = bert_score(
        candidates,
        references,
        lang=lang,
        verbose=True,
    )
    bert_f1 = float(F1.mean().item())
    print(f"  [{label}] BERTScore_F1: {bert_f1:.4f}")
    scores["BERTScore_F1"] = bert_f1

    return scores


# ---------------------------------------------------------
# Argparser & main
# ---------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lora_dir",
        required=True,
        help="Folder adapter QLoRA (mis. models/blip2_en_qlora/best_epoch10)",
    )
    ap.add_argument("--test_list", required=True, help="TXT daftar path gambar test.")
    ap.add_argument("--gt_jsonl", required=True, help="JSONL bilingual test (caption_en & caption_id).")
    ap.add_argument("--prompt", default="", help="Prompt teks untuk BLIP2 (boleh kosong, biasanya '').")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--out_dir", default="eval_out_qlora_bilingual")
    return ap.parse_args()


def main():
    args = parse_args()

    test_list_path = Path(args.test_list)
    gt_jsonl = Path(args.gt_jsonl)
    out_dir = Path(args.out_dir)
    lora_dir = Path(args.lora_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    assert test_list_path.exists(), f"test_list tidak ditemukan: {test_list_path}"
    assert gt_jsonl.exists(), f"gt_jsonl tidak ditemukan: {gt_jsonl}"
    assert lora_dir.exists(), f"lora_dir tidak ditemukan: {lora_dir}"

    img_paths = load_paths(test_list_path)
    print(f"[DATA] test images: {len(img_paths)}")

    # 1) Build COCO GT EN & ID
    coco_en_path = build_coco_from_jsonl(
        gt_jsonl,
        img_paths,
        caption_field="caption_en",
        suffix="en",
    )
    coco_id_path = build_coco_from_jsonl(
        gt_jsonl,
        img_paths,
        caption_field="caption_id",
        suffix="id",
    )

    print(f"[GT EN] COCO annotations: {coco_en_path}")
    print(f"[GT ID] COCO annotations: {coco_id_path}")

    coco_en = COCO(str(coco_en_path))
    coco_id = COCO(str(coco_id_path))

    # 2) Generate EN captions (QLoRA)
    preds_en_by_path = generate_captions_en(
        lora_dir=lora_dir,
        img_paths=img_paths,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    preds_en_path = out_dir / "preds_en.json"
    save_preds_for_coco(preds_en_by_path, coco_en, preds_en_path)
    print(f"[OUT] preds EN COCO saved to: {preds_en_path}")

    # 3) Translate EN→ID (MarianMT)
    preds_id_by_path = translate_preds_en_to_id(preds_en_by_path)
    preds_id_path = out_dir / "preds_id.json"
    save_preds_for_coco(preds_id_by_path, coco_id, preds_id_path)
    print(f"[OUT] preds ID COCO saved to: {preds_id_path}")

    # 4) Eval EN & ID
    scores_en = eval_metrics(coco_en, preds_en_path, lang="en", label="EN")
    scores_id = eval_metrics(coco_id, preds_id_path, lang="id", label="ID")

    # 5) Simpan summary gabungan (JSON)
    summary = {"EN": scores_en, "ID": scores_id}
    summary_path = out_dir / "scores_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] summary bilingual → {summary_path}")

    # 6) Simpan juga ke Excel gabungan
    rows = []
    for lang_label, sc in summary.items():
        row = {"language": lang_label}
        row.update(sc)
        rows.append(row)

    df = pd.DataFrame(rows, columns=["language", "METEOR", "CIDEr", "BERTScore_F1"])
    xlsx_path = out_dir / "scores_summary.xlsx"
    df.to_excel(xlsx_path, index=False)
    print(f"[DONE] summary Excel → {xlsx_path}")

    print("=== FINAL SCORES (QLORA BILINGUAL) ===")
    for lang_label, sc in summary.items():
        print(f"[{lang_label}]")
        for k, v in sc.items():
            print(f"  {k}: {v:.4f}")
        print()


if __name__ == "__main__":
    main()
