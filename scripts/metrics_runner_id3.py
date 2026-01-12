# scripts/metrics_runner_id3.py
"""
Hitung METEOR, CIDEr, BERTScore untuk model BLIP2 + QLoRA di test set.

Contoh pakai (Bahasa Indonesia):
python scripts/metrics_runner_id3.py ^
  --model_dir models/blip2_id_qlora_batch8/best_epoch50 ^
  --base_model_id Salesforce/blip2-opt-2.7b ^
  --test_list data/splits/test.txt ^
  --gt_jsonl data/labels/captions_bilingual_test.jsonl ^
  --gt_caption_field caption_id ^
  --prompt "Deskripsikan gambar dalam Bahasa Indonesia." ^
  --out_dir eval_out_id
"""

import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HOME", r"E:\\hf_cache")

import json
import argparse
from pathlib import Path
from typing import List, Dict

from PIL import Image
import torch
from tqdm import tqdm

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import PeftModel

from pycocotools.coco import COCO
from pycocoevalcap.cider.cider import Cider
from nltk.translate.meteor_score import meteor_score
from bert_score import score as bert_score


# ---------- helper: load list gambar ----------
def load_paths(list_path: Path) -> List[str]:
    return [
        ln.strip()
        for ln in list_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


# ---------- helper: bangun COCO dari JSONL ----------
def build_coco_from_jsonl(
    jsonl_path: Path,
    test_list: List[str],
    caption_field: str = "caption_id",
) -> Path:
    """
    Bangun file COCO captions dari JSONL bilingual.
    Match gambar berdasarkan nama file (basename).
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
        raise RuntimeError("Tidak ada (image, caption) yang cocok dengan test_list.")

    images = []
    anns = []
    ann_id = 1

    # id gambar urut mulai 1
    for i, (img, cap) in enumerate(sorted(set(pairs)), start=1):
        images.append({"id": i, "file_name": img})
        anns.append({"id": ann_id, "image_id": i, "caption": cap})
        ann_id += 1

    coco = {
        "type": "captions",
        "images": images,
        "annotations": anns,
        "licenses": [],
        "info": {"description": "GT for image captioning (test set)"},
    }

    out_coco = jsonl_path.parent / "gt_coco_test.json"
    out_coco.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_coco


# ---------- helper: hapus prompt di depan caption ----------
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


# ---------- helper: load BLIP2 QLoRA ----------
def load_blip2_qlora(base_model_id: str, lora_dir: Path):
    print(f"[BASE] loading base BLIP2 from HF: {base_model_id}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = Blip2ForConditionalGeneration.from_pretrained(
        base_model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    print(f"[LoRA] loading adapter from: {lora_dir}")
    model = PeftModel.from_pretrained(base, lora_dir)
    model.eval()
    return model


# ---------- helper: inference ----------
def generate_captions(
    model_dir: Path,
    base_model_id: str,
    img_paths: List[str],
    prompt: str,
    max_new_tokens: int = 30,
) -> Dict[str, str]:
    """
    Return: dict {path_as_posix: caption_str}
    """
    print(f"[MODEL] LoRA dir: {model_dir}")
    processor = Blip2Processor.from_pretrained(base_model_id)
    model = load_blip2_qlora(base_model_id, model_dir)
    device = next(model.parameters()).device
    print(f"[DEVICE] {device}")

    preds_by_path: Dict[str, str] = {}
    BATCH = 4

    for i in tqdm(range(0, len(img_paths), BATCH), desc="Inference"):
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
            )

        caps = processor.batch_decode(out_ids, skip_special_tokens=True)
        for raw_path, cap in zip(used_paths, caps):
            path_norm = Path(raw_path).as_posix()
            preds_by_path[path_norm] = strip_prompt_prefix(cap, prompt)

    # debug beberapa contoh
    print("[DEBUG] contoh prediksi:")
    for k, v in list(preds_by_path.items())[:5]:
        print("  ", k, "->", repr(v))

    return preds_by_path


# ---------- helper: simpan preds ke format COCO ----------
def save_preds_for_coco(
    preds_by_path: Dict[str, str],
    coco_gt: COCO,
    out_path: Path,
):
    items = []
    for img in coco_gt.dataset["images"]:
        file_name = Path(img["file_name"]).as_posix()
        cap = preds_by_path.get(file_name, "")

        # fallback: cocokkan berdasarkan basename kalau path beda
        if not cap:
            base = Path(file_name).name
            for k, v in preds_by_path.items():
                if Path(k).name == base:
                    cap = v
                    break

        items.append({"image_id": img["id"], "caption": cap})

    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- argparser ----------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Folder LoRA (mis. best_epoch50)")
    ap.add_argument("--base_model_id", default="Salesforce/blip2-opt-2.7b")
    ap.add_argument("--test_list", required=True, help="TXT daftar path gambar test")
    ap.add_argument("--gt_coco", default="", help="Opsional: COCO GT. Kalau kosong, pakai --gt_jsonl")
    ap.add_argument("--gt_jsonl", default="", help="JSONL bilingual caption test")
    ap.add_argument("--gt_caption_field", default="caption_id", help="caption_id / caption_en")
    ap.add_argument("--prompt", default="", help="Prompt teks untuk BLIP2 (boleh kosong)")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--out_dir", default="eval_out_id3")
    return ap.parse_args()


# ---------- main ----------
def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    test_list_path = Path(args.test_list)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert model_dir.exists(), f"model_dir tidak ditemukan: {model_dir}"
    assert test_list_path.exists(), f"test_list tidak ditemukan: {test_list_path}"

    img_paths = load_paths(test_list_path)
    print(f"[DATA] test images: {len(img_paths)}")

    # 1) GT COCO
    if args.gt_coco:
        coco_ann_path = Path(args.gt_coco)
    else:
        assert args.gt_jsonl, "Kalau --gt_coco kosong, wajib isi --gt_jsonl."
        coco_ann_path = build_coco_from_jsonl(
            Path(args.gt_jsonl),
            img_paths,
            args.gt_caption_field,
        )
    print(f"[GT] COCO annotations: {coco_ann_path}")
    coco_gt = COCO(str(coco_ann_path))

    # 2) generate preds
    preds_by_path = generate_captions(
        model_dir=model_dir,
        base_model_id=args.base_model_id,
        img_paths=img_paths,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    preds_path = out_dir / "preds.json"
    save_preds_for_coco(preds_by_path, coco_gt, preds_path)
    print(f"[OUT] preds saved to: {preds_path}")

    # 3) siapkan struktur evaluasi
    print("[EVAL] loading predictions into COCO...")
    coco_res = coco_gt.loadRes(str(preds_path))

    img_ids = coco_gt.getImgIds()

    # COCO-style dict teks untuk METEOR & CIDEr
    gts_text: Dict[int, list] = {}
    res_text: Dict[int, list] = {}

    for img_id in img_ids:
        gts = coco_gt.imgToAnns[img_id]
        gts_text[img_id] = [ann["caption"] for ann in gts]

        ann_ids = coco_res.getAnnIds(imgIds=img_id)
        res = coco_res.loadAnns(ann_ids)
        res_text[img_id] = [ann["caption"] for ann in res] if res else [""]

    scores: Dict[str, float] = {}

    # ---- METEOR (NLTK) ----
    print("[EVAL] METEOR (NLTK) ...")
    meteor_scores = []
    for img_id in img_ids:
        refs = gts_text[img_id]                   # list[str]
        hyps = res_text.get(img_id, [""]) or [""] # list[str]
        hyp = hyps[0]

        refs_tok = [r.split() for r in refs]
        hyp_tok = hyp.split() if hyp else []
        meteor_scores.append(meteor_score(refs_tok, hyp_tok))

    meteor_mean = sum(meteor_scores) / max(1, len(meteor_scores))
    print(f"  METEOR: {meteor_mean:.4f}")
    scores["METEOR"] = float(meteor_mean)

    # ---- CIDEr ----
    print("[EVAL] CIDEr ...")
    cider = Cider()
    # Cider butuh dict: {img_id: ["caption", ...]}
    cider_score, _ = cider.compute_score(gts_text, res_text)
    if isinstance(cider_score, list):
        cider_score = sum(cider_score) / len(cider_score)
    print(f"  CIDEr: {cider_score:.4f}")
    scores["CIDEr"] = float(cider_score)

    # ---- BERTScore (pengganti SPICE) ----
    print("[EVAL] BERTScore ...")
    # pakai 1 GT caption per image (dataset kamu memang 1 per gambar)
    references = [
        (gts_text[img_id][0] if gts_text[img_id] else "")
        for img_id in img_ids
    ]
    candidates = [
        (res_text[img_id][0] if res_text[img_id] else "")
        for img_id in img_ids
    ]

    # Bahasa Indonesia → lang="id" (pakai multilingual model)
    P, R, F1 = bert_score(
        candidates,
        references,
        lang="id",
        verbose=True,
    )
    bert_f1 = float(F1.mean().item())
    print(f"  BERTScore_F1: {bert_f1:.4f}")
    scores["BERTScore_F1"] = bert_f1

    # 4) simpan ringkasan
    summary_path = out_dir / "scores_summary.json"
    summary_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"[DONE] summary → {summary_path}")
    print("=== FINAL SCORES ===")
    for k, v in scores.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
