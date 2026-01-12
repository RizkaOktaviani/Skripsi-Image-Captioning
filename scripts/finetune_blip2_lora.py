# -*- coding: utf-8 -*-
# scripts/finetune_blip2_lora.py
#
# Fine-tune BLIP-2 (OPT-2.7B) + LoRA (attention-only) untuk caption Bahasa Indonesia.
# Tahan banting: skip gambar korup, collate aman, batch kosong diskip, FP16, grad-ckpt.
# Default jalan "mode ringan" dulu (epochs=1, batch=1) — tinggal scale up di sys.argv.

import os, json, math, argparse, csv, random
from pathlib import Path
from typing import List, Dict

from PIL import Image, ImageFile, UnidentifiedImageError
ImageFile.LOAD_TRUNCATED_IMAGES = True  # izinkan JPG terpotong

import torch
from torch.utils.data import Dataset, DataLoader

# AMP kompatibel lintas versi Torch
try:
    from torch.cuda.amp import GradScaler, autocast  # Torch < 2.1
except Exception:
    from torch.amp import GradScaler, autocast       # Torch >= 2.1

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model


# ============== Utils ==============
def set_env():
    os.environ.setdefault("HF_HOME", r"E:\hf_cache")
    os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============== Dataset ==============
class CapsDataset(Dataset):
    """
    list_txt     : satu path gambar per baris (relatif terhadap images_root atau absolut)
    labels_jsonl : JSONL dengan field: image_path, caption_en, caption_id
    """
    def __init__(self, list_txt: str, labels_jsonl: str, caption_field: str = "caption_id", images_root: str = None):
        self.images_root = Path(images_root) if images_root else None

        # baca daftar gambar
        with open(list_txt, encoding="utf-8") as f:
            self.paths: List[str] = [ln.strip() for ln in f if ln.strip()]

        # peta image_path -> caption
        capmap: Dict[str, str] = {}
        with open(labels_jsonl, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                capmap[o["image_path"]] = o[caption_field]

        # keep only yang ada caption
        self.items = [p for p in self.paths if p in capmap]
        self.capmap = capmap

    def __len__(self): return len(self.items)

    def __getitem__(self, idx: int):
        rel = self.items[idx]
        p = Path(rel)
        if self.images_root and not p.is_absolute():
            p = self.images_root / rel
        try:
            img = Image.open(p).convert("RGB")
            cap = self.capmap[rel]
            return {"ok": True, "image": img, "caption": cap}
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            # tandai item bermasalah agar bisa diskip di collate
            return {"ok": False, "path": str(p), "err": repr(e)}


def simple_collate(batch):
    images, captions = [], []
    bad = []
    for b in batch:
        if b.get("ok"):
            images.append(b["image"])
            captions.append(b["caption"])
        else:
            bad.append((b.get("path"), b.get("err")))
    if bad:
        print(f"[WARN] skip {len(bad)} broken images. sample:", bad[:3])
    return {"images": images, "captions": captions}


def save_ckpt(model_peft, epoch: int, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / tag
    model_peft.save_pretrained(ckpt)
    (ckpt / "info.txt").write_text(f"epoch={epoch}\n", encoding="utf-8")
    print(f"[SAVE] {ckpt}")


# ============== Training ==============
def main():
    set_env()

    ap = argparse.ArgumentParser()
    # Data
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--val_list", required=True)
    ap.add_argument("--labels_jsonl", required=True)
    ap.add_argument("--images_root", default="data")
    ap.add_argument("--caption_field", default="caption_id")
    # Model & output
    ap.add_argument("--model_id", default="Salesforce/blip2-opt-2.7b")  # aman untuk 12GB
    ap.add_argument("--out_dir", default="models/blip2_id_lora")
    ap.add_argument("--prompt", default="Deskripsikan gambar dalam Bahasa Indonesia.")
    # Train setup
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--num_workers", type=int, default=0)  # Windows-safe
    ap.add_argument("--mixed_precision", choices=["fp16", "bf16", "none"], default="fp16")
    ap.add_argument("--seed", type=int, default=42)
    # LoRA (ringan)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true", help="aktifkan gradient checkpointing")
    # Saving & logging
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--save_top_k", type=int, default=3)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--log_csv", default="training_log.csv")
    args = ap.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try: torch.set_float32_matmul_precision("medium")
    except Exception: pass

    # ===== Data
    train_ds = CapsDataset(args.train_list, args.labels_jsonl, args.caption_field, args.images_root)
    val_ds   = CapsDataset(args.val_list,   args.labels_jsonl, args.caption_field, args.images_root)
    print(f"[DATA] train={len(train_ds)}  val={len(val_ds)}")

    processor = Blip2Processor.from_pretrained(args.model_id)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=False, collate_fn=simple_collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=False, collate_fn=simple_collate,
    )

    # ===== Model + LoRA
    print("[MODEL] loading base model…")
    model = Blip2ForConditionalGeneration.from_pretrained(args.model_id)
    model.to(device)

    # LoRA utk BLIP-2 + OPT (CAUSAL LM) — ATTENTION-ONLY (ringan)
    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # tanpa fc1/fc2
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        modules_to_save=["lm_head"],
    )
    model = get_peft_model(model, lcfg)

    if args.grad_ckpt:
        try:
            model.gradient_checkpointing_enable()
            print("[MODEL] gradient checkpointing enabled.")
        except Exception as e:
            print(f"[WARN] gagal enable grad_ckpt: {e}")
    model.print_trainable_parameters()
    model.train()

    # ===== Optim & sched
    optim = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    num_steps = steps_per_epoch * max(1, args.epochs)
    sched = get_cosine_schedule_with_warmup(optim, int(args.warmup_ratio * num_steps), num_steps)
    # pakai API baru GradScaler('cuda', ...)
    scaler = GradScaler("cuda", enabled=(args.mixed_precision != "none" and device.type == "cuda"))

    # ===== Output & logger
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / args.log_csv).open("w", newline="", encoding="utf-8") as fcsv:
        csv.writer(fcsv).writerow(
            ["epoch", "global_step", "train_loss_epoch", "val_loss", "val_token_acc", "train_token_acc"]
        )

    def pack_batch(images, captions):
        if len(images) == 0:  # guard batch kosong
            return None
        B = len(images)
        inputs = processor(images=images, text=[args.prompt]*B, return_tensors="pt", padding=True)
        tok = processor.tokenizer
        labels = tok(captions, return_tensors="pt", padding=True, truncation=True).input_ids
        if tok.pad_token_id is not None:
            labels[labels == tok.pad_token_id] = -100
        inputs["labels"] = labels
        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device, non_blocking=True)
        return inputs

    @torch.no_grad()
    def eval_val():
        model.eval()
        tot_loss, tot_tok, tot_correct = 0.0, 0, 0
        for batch in val_loader:
            if not batch["images"]:
                continue
            inputs = pack_batch(batch["images"], batch["captions"])
            if inputs is None:
                continue
            with autocast(enabled=(args.mixed_precision != "none" and device.type == "cuda"),
                          dtype=(torch.float16 if args.mixed_precision == "fp16"
                                 else torch.bfloat16 if args.mixed_precision == "bf16"
                                 else torch.float32)):
                out = model(**inputs)
                loss = out.loss
                logits = out.logits
                labels = inputs["labels"]

            tot_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            mask = labels.ne(-100)
            tot_tok += mask.sum().item()
            tot_correct += (preds.eq(labels) & mask).sum().item()

        model.train()
        val_loss = tot_loss / max(1, len(val_ds))
        token_acc = (tot_correct / max(1, tot_tok)) if tot_tok else 0.0
        return val_loss, token_acc

    # baseline sebelum training (epoch 00)
    val0, acc0 = eval_val()
    print(f"[EPOCH 00] val_loss={val0:.4f}  val_token_acc={acc0*100:.2f}%")
    with (out_dir / args.log_csv).open("a", newline="", encoding="utf-8") as fcsv:
        csv.writer(fcsv).writerow([0, 0, "nan", f"{val0:.6f}", f"{acc0:.6f}", "nan"])

    # ===== Loop training
    best_list = []   # [(val_loss, epoch, tag)]
    best_val = float("inf")
    global_step = 0

    for ep in range(1, args.epochs + 1):
        running_epoch_loss, running_batches = 0.0, 0
        train_tok, train_correct = 0, 0

        for step, batch in enumerate(train_loader, 1):
            if not batch["images"]:
                continue
            inputs = pack_batch(batch["images"], batch["captions"])
            if inputs is None:
                continue

            with autocast(enabled=(args.mixed_precision != "none" and device.type == "cuda"),
                          dtype=(torch.float16 if args.mixed_precision == "fp16"
                                 else torch.bfloat16 if args.mixed_precision == "bf16"
                                 else torch.float32)):
                out = model(**inputs)
                loss = out.loss / args.grad_accum
                logits = out.logits
                labels = inputs["labels"]

            # token-level train accuracy
            preds = logits.argmax(dim=-1)
            mask = labels.ne(-100)
            train_tok     += mask.sum().item()
            train_correct += (preds.eq(labels) & mask).sum().item()

            scaler.scale(loss).backward()
            running_epoch_loss += loss.item()
            running_batches += 1

            if step % args.grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1

                if args.log_every and (global_step % args.log_every == 0):
                    print(f"[EP {ep:02d} | step {global_step}] train_loss(step_avg)={running_epoch_loss/max(1,running_batches):.4f}")

        # ---- end epoch: eval & log
        val_loss, val_acc = eval_val()
        train_epoch_avg = running_epoch_loss / max(1, running_batches)
        train_acc = (train_correct / max(1, train_tok)) if train_tok else 0.0

        # print ala Keras
        print(
            f"accuracy: {train_acc:.4f} - loss: {train_epoch_avg:.4f} "
            f"- val_accuracy: {val_acc:.4f} - val_loss: {val_loss:.4f}"
        )

        with (out_dir / args.log_csv).open("a", newline="", encoding="utf-8") as fcsv:
            csv.writer(fcsv).writerow([
                ep, global_step,
                f"{train_epoch_avg:.6f}",
                f"{val_loss:.6f}",
                f"{val_acc:.6f}",
                f"{train_acc:.6f}",
            ])

        # simpan best-k
        tag = f"epoch{ep:02d}"
        if val_loss < best_val:
            best_val = val_loss
        if len(best_list) < args.save_top_k or val_loss < max(x[0] for x in best_list):
            save_ckpt(model, ep, out_dir, f"best_{tag}")
            best_list.append((val_loss, ep, f"best_{tag}"))
            best_list = sorted(best_list, key=lambda x: x[0])[: args.save_top_k]

        # simpan periodik
        if args.save_every and ep % args.save_every == 0:
            save_ckpt(model, ep, out_dir, tag)

    save_ckpt(model, ep, out_dir, "last")
    print("[DONE] training complete. Logs →", out_dir / args.log_csv)


if __name__ == "__main__":
    import sys
    # MODE RINGAN DULU (uji cepat). Setelah lancar, naikkan epochs & grad_accum, aktifkan save_every.
    sys.argv = [
        "finetune_blip2_lora.py",
        "--model_id", "Salesforce/blip2-opt-2.7b",
        "--images_root", "data",
        "--labels_jsonl", "data/labels/captions_bilingual.jsonl",
        "--train_list", "data/splits/train.txt",
        "--val_list", "data/splits/val.txt",
        "--caption_field", "caption_id",
        "--out_dir", "models/blip2_id_lora",

        "--epochs", "1",
        "--batch_size", "1",
        "--grad_accum", "4",
        "--mixed_precision", "fp16",
        "--grad_ckpt",
        "--save_every", "0",
        "--save_top_k", "1",
    ]
    main()
