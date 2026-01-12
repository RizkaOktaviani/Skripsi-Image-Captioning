# -*- coding: utf-8 -*-
"""
scripts/train_blip2_qlora.py

BLIP-2 (Salesforce/blip2-opt-2.7b) + QLoRA (4-bit NF4) untuk image captioning.
- Hemat VRAM (4-bit) + LoRA attention-only
- FP16 autocast, optional gradient checkpointing
- Skip gambar rusak, progress bar, checkpoint: best, periodik, dan milestones spesifik
- CSV log metrik (train/val)
"""

import os, json, math, csv, argparse, random
from pathlib import Path
from typing import List, Dict, Tuple

from PIL import Image, ImageFile, UnidentifiedImageError
ImageFile.LOAD_TRUNCATED_IMAGES = True  # izinkan JPEG terpotong

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# AMP (API baru preferred; fallback ke cuda.amp bila tidak ada)
try:
    from torch.amp import GradScaler, autocast
    AMP_NEW = True
except Exception:
    from torch.cuda.amp import GradScaler, autocast
    AMP_NEW = False

from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig, get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# ---------------- env & seed ----------------
def set_env():
    os.environ.setdefault("HF_HOME", r"E:\hf_cache")
    os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try: torch.set_float32_matmul_precision("medium")
    except Exception: pass

def set_seed(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------------- path utils ----------------
def norm_path_like_jsonl(x: str) -> str:
    """Samakan format path dari splits & JSONL: backslash->slash, buang './' dan prefiks 'data/'."""
    s = x.replace("\\", "/").lstrip("./")
    if s.startswith("data/"):
        s = s[5:]
    return s

# ---------------- dataset ----------------
class CapsDataset(Dataset):
    """list_txt berisi path per baris; labels_jsonl punya image_path & caption_en/caption_id."""
    def __init__(self, list_txt: str, labels_jsonl: str, caption_field: str, images_root: str):
        self.images_root = Path(images_root)

        # base path = current working directory (misal: E:\SKRIPSI RIZKA)
        base = Path.cwd()

        # ----- path untuk train/val list -----
        lt_path = Path(list_txt)
        if not lt_path.is_absolute():
            lt_path = base / lt_path

        print(f"[DEBUG] train/val list path: {lt_path}")
        if not lt_path.is_file():
            raise FileNotFoundError(f"train/val list tidak ditemukan: {lt_path}")

        with lt_path.open(encoding="utf-8") as f:
            raw = [ln.strip() for ln in f if ln.strip()]
        paths = [norm_path_like_jsonl(p) for p in raw]

        # ----- path untuk labels_jsonl -----
        lab_path = Path(labels_jsonl)
        if not lab_path.is_absolute():
            lab_path = base / lab_path

        print(f"[DEBUG] labels_jsonl path: {lab_path}")
        if not lab_path.is_file():
            raise FileNotFoundError(f"labels_jsonl tidak ditemukan: {lab_path}")

        capmap: Dict[str, str] = {}
        with lab_path.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                capmap[norm_path_like_jsonl(o["image_path"])] = o[caption_field]

        self.items = [p for p in paths if p in capmap]
        self.capmap = capmap

        print(f"[DATASET] {lt_path.name}: {len(self.items)} samples (dari {len(paths)} path)")


    def __len__(self): return len(self.items)

    def __getitem__(self, idx: int):
        rel = self.items[idx]
        fp = self.images_root / rel
        try:
            img = Image.open(fp).convert("RGB")
            return {"ok": True, "image": img, "caption": self.capmap[rel]}
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            return {"ok": False, "path": str(fp), "err": repr(e)}

def collate_safe(batch):
    images, captions, bad = [], [], []
    for b in batch:
        if b.get("ok"):
            images.append(b["image"]); captions.append(b["caption"])
        else:
            bad.append((b.get("path"), b.get("err")))
    if bad:
        print(f"[WARN] skip {len(bad)} broken images. sample:", bad[:3])
    return {"images": images, "captions": captions}

# ---------------- helpers ----------------
def save_ckpt(model_peft, out_dir: Path, tag: str, epoch: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / tag
    model_peft.save_pretrained(ckpt)
    (ckpt / "info.txt").write_text(f"epoch={epoch}\n", encoding="utf-8")
    print(f"[SAVE] {ckpt}")

def pack_batch(processor, device, images, captions, _prompt_unused: str = ""):
    """
    TRAINING FIX: gunakan CAPTION sebagai decoder_input_ids dan juga sebagai labels,
    supaya panjang sequence identik (hindari error batch_size mismatch).
    """
    if not images:
        return None

    max_len = 64  # boleh dinaikkan jika caption panjang
    enc = processor(
        images=images,
        text=captions,                 # decoder input dari caption
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    )

    tok = processor.tokenizer
    labels = tok(
        captions,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    ).input_ids

    if tok.pad_token_id is not None:
        labels[labels == tok.pad_token_id] = -100

    enc["labels"] = labels

    for k, v in list(enc.items()):
        if isinstance(v, torch.Tensor):
            enc[k] = v.to(device, non_blocking=True)
    return enc

@torch.no_grad()
def evaluate(model, processor, device, loader, prompt, mixed_precision) -> Tuple[float, float]:
    model.eval()
    tot_loss, tot_tok, tot_correct = 0.0, 0, 0
    for batch in loader:
        if not batch["images"]:
            continue
        inputs = pack_batch(processor, device, batch["images"], batch["captions"], prompt)
        if inputs is None:
            continue

        if AMP_NEW:
            ctx = autocast(device_type="cuda", dtype=torch.float16, enabled=(mixed_precision!="none" and device.type=="cuda"))
        else:
            ctx = autocast(enabled=(mixed_precision!="none" and device.type=="cuda"))

        with ctx:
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
    val_loss = tot_loss / max(1, len(loader.dataset))
    token_acc = (tot_correct / max(1, tot_tok)) if tot_tok else 0.0
    return val_loss, token_acc

# ---------------- main ----------------
def main():
    set_env()
    ap = argparse.ArgumentParser()
    # data
    # data
    ap.add_argument("--images_root", default="data")
    ap.add_argument("--labels_jsonl", required=True)

    # FIXED PATH (HARD-CODED) - hanya pakai train.txt (80%)
    DEFAULT_TRAIN_LIST = "data/splits8020/train.txt"

    ap.add_argument("--train_list", default=DEFAULT_TRAIN_LIST)
    ap.add_argument("--val_ratio", type=float, default=0.1,
                    help="Porsi dari data train.txt yang dipakai sebagai validation (misal 0.1 = 10%)")

    ap.add_argument("--caption_field", choices=["caption_id","caption_en"], default="caption_id")
    # model/out
    ap.add_argument("--model_id", default="Salesforce/blip2-opt-2.7b")
    ap.add_argument("--out_dir", default="models/blip2_en_qlora_8020")
    ap.add_argument("--resume_lora_dir", default="",
                    help="Folder LoRA lama (best_epochXX) kalau mau lanjut training")
    ap.add_argument("--prompt", default="Deskripsikan gambar dalam Bahasa Indonesia.")  # dipakai saat inference

    # train
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--num_workers", type=int, default=0)   # Windows-safe
    ap.add_argument("--mixed_precision", choices=["fp16","bf16","none"], default="fp16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad_ckpt", action="store_true")
    # LoRA
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    # saving & logs
    ap.add_argument("--save_every", type=int, default=5,
                    help="Simpan periodik tiap N epoch (0=off)")
    ap.add_argument("--save_top_k", type=int, default=3,
                    help="Simpan K checkpoint terbaik berdasar val_loss")
    ap.add_argument("--save_milestones", type=int, nargs="*", default=[],
                    help="Epoch spesifik untuk disimpan, contoh: --save_milestones 10 20 30 40 50")
    # logging
    ap.add_argument("--log_csv", default="training_log.csv",
                    help="Nama file CSV untuk log training/validasi")
    ap.add_argument("--log_every", type=int, default=50,
                    help="Tampilkan progress setiap N global step")

    # early stopping
    ap.add_argument("--early_stop_patience", type=int, default=7,
                    help="Hentikan training jika val_loss tidak membaik selama N epoch (0=non-aktif)")

    # optimizer
    ap.add_argument("--use_8bit_optimizer", action="store_true", help="use bitsandbytes AdamW8bit")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    # datasets & loaders
    # Pakai SEMUA data dari train.txt sebagai data training.
    # Dataset yang sama juga dipakai untuk "val" hanya untuk monitoring (tidak ada data yang dibuang).
    train_ds = CapsDataset(args.train_list, args.labels_jsonl, args.caption_field, args.images_root)
    val_ds   = train_ds  # val = train (hanya untuk hitung val_loss di log)

    print(f"[DATA] total={len(train_ds)}  train={len(train_ds)}  (val memakai data yang sama untuk monitoring)")

    processor = Blip2Processor.from_pretrained(args.model_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type=="cuda"),
                              persistent_workers=False, collate_fn=collate_safe)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=(device.type=="cuda"),
                              persistent_workers=False, collate_fn=collate_safe)

    # -------- QLoRA: load 4-bit --------
    print("[MODEL] loading base model in 4-bit (NF4)…")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = Blip2ForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=torch.float16,  # pengganti torch_dtype
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.grad_ckpt,
    )
    if args.grad_ckpt:
        print("[MODEL] gradient checkpointing enabled.")

    # LoRA attention-only (ringan & stabil)
    if args.resume_lora_dir:
        # LANJUTKAN dari LoRA lama
        ckpt_dir = Path(args.resume_lora_dir)
        print(f"[RESUME] load LoRA dari {ckpt_dir}")
        model = PeftModel.from_pretrained(model, ckpt_dir)
    else:
        # TRAIN BARU dari base model
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj","k_proj","v_proj","out_proj"],
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            modules_to_save=["lm_head"],
        )
        model = get_peft_model(model, lcfg)

    model.print_trainable_parameters()
    model.train()

    # optimizer & scheduler
    if args.use_8bit_optimizer:
        try:
            import bitsandbytes as bnb
            optim = bnb.optim.AdamW8bit(
                (p for p in model.parameters() if p.requires_grad),
                lr=args.lr, weight_decay=args.weight_decay,
            )
            print("[OPTIM] AdamW8bit (bitsandbytes)")
        except Exception as e:
            print(f"[WARN] AdamW8bit unavailable ({e}); fallback to torch AdamW.")
            optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=args.lr, weight_decay=args.weight_decay)
    else:
        optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_steps = steps_per_epoch * max(1, args.epochs)
    sched = get_cosine_schedule_with_warmup(optim, int(args.warmup_ratio * total_steps), total_steps)
    scaler = GradScaler(device="cuda" if AMP_NEW else None,
                        enabled=(args.mixed_precision != "none" and device.type=="cuda"))

    # logs
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / args.log_csv
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch","global_step","train_loss_epoch","val_loss","val_token_acc","train_token_acc"])

    # baseline
    val0, acc0 = evaluate(model, processor, device, val_loader, args.prompt, args.mixed_precision)
    print(f"[EPOCH 00] val_loss={val0:.4f}  val_token_acc={acc0*100:.2f}%")
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([0, 0, "nan", f"{val0:.6f}", f"{acc0:.6f}", "nan"])

    # train loop
    best_list: List[Tuple[float,int,str]] = []
    best_val = float("inf")
    global_step = 0
    no_improve = 0               # counter untuk early stopping
    milestones = set(args.save_milestones or [])
    last_epoch = 0               # nyimpan epoch terakhir yang benar-benar dijalankan

    for ep in range(1, args.epochs + 1):
        running_loss, running_batches = 0.0, 0
        train_tok, train_correct = 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}")
        for step, batch in enumerate(pbar, 1):
            if not batch["images"]:
                continue

            inputs = pack_batch(processor, device, batch["images"], batch["captions"], args.prompt)
            if inputs is None:
                continue

            if AMP_NEW:
                ctx = autocast(device_type="cuda", dtype=torch.float16, enabled=(args.mixed_precision!="none" and device.type=="cuda"))
            else:
                ctx = autocast(enabled=(args.mixed_precision!="none" and device.type=="cuda"))

            with ctx:
                out = model(**inputs)
                loss = out.loss / args.grad_accum
                logits = out.logits
                labels = inputs["labels"]

            # token-level train acc
            preds = logits.argmax(dim=-1)
            mask = labels.ne(-100)
            train_tok     += mask.sum().item()
            train_correct += (preds.eq(labels) & mask).sum().item()

            scaler.scale(loss).backward()
            running_loss += loss.item(); running_batches += 1

            if step % args.grad_accum == 0:
                scaler.step(optim); scaler.update()
                optim.zero_grad(set_to_none=True); sched.step(); global_step += 1
                if args.log_every and (global_step % args.log_every == 0):
                    pbar.set_postfix(loss=f"{running_loss/max(1,running_batches):.4f}")

        # end epoch
        val_loss, val_acc = evaluate(model, processor, device, val_loader, args.prompt, args.mixed_precision)
        train_loss_epoch = running_loss / max(1, running_batches)
        train_acc = (train_correct / max(1, train_tok)) if train_tok else 0.0
        last_epoch = ep  # update epoch terakhir yang dijalankan

        print(f"accuracy: {train_acc:.4f} - loss: {train_loss_epoch:.4f} - val_accuracy: {val_acc:.4f} - val_loss: {val_loss:.4f}")
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, global_step,
                                    f"{train_loss_epoch:.6f}",
                                    f"{val_loss:.6f}",
                                    f"{val_acc:.6f}",
                                    f"{train_acc:.6f}"])

        tag = f"epoch{ep:02d}"

        # cek improvement val_loss (buat early stopping)
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
        else:
            no_improve += 1

        # simpan best-k (berdasar val_loss)
        if len(best_list) < args.save_top_k or val_loss < max(x[0] for x in best_list):
            save_ckpt(model, out_dir, f"best_{tag}", ep)
            best_list.append((val_loss, ep, f"best_{tag}"))
            best_list = sorted(best_list, key=lambda x: x[0])[:args.save_top_k]

        # simpan periodik tiap N epoch (default: 5)
        if args.save_every and (ep % args.save_every == 0):
            save_ckpt(model, out_dir, tag, ep)

        # simpan milestones spesifik (kalau diisi)
        if milestones and (ep in milestones):
            save_ckpt(model, out_dir, tag, ep)

        # EARLY STOPPING
        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"[EARLY STOP] val_loss tidak membaik selama {no_improve} epoch berturut-turut. Stop di epoch {ep}.")
            break

    # simpan checkpoint 'last' dari epoch terakhir yang dijalankan
    save_ckpt(model, out_dir, "last", last_epoch)
    print(f"[DONE] training complete. Last epoch = {last_epoch}. Logs → {csv_path}")


    print(f"[CONFIG] train_list = {args.train_list}")
    print(f"[CONFIG] val_ratio  = {args.val_ratio}")

if __name__ == "__main__":
    main()
