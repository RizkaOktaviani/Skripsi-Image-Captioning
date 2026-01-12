import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Path log training — ganti sesuai model mana yang dianalisis
LOG_CSV = Path("models/blip2_en_qlora_8020/training_log.csv")
# LOG_CSV = Path("models/blip2_en_qlora/training_log.csv")

OUT_DIR = Path("plots8020_train")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# 1) BACA LOG
# =========================
df = pd.read_csv(LOG_CSV)
df = df.sort_values(["epoch", "global_step"]).reset_index(drop=True)

# kalau ada epoch 0 (baseline), tetap boleh tampil
max_epoch = int(df["epoch"].max())

# =========================
# 2) PLOT TRAIN LOSS SAJA
# =========================
# pastikan train_loss_epoch numerik (kadang epoch 0 berisi "nan" string)
df["train_loss_epoch"] = pd.to_numeric(df["train_loss_epoch"], errors="coerce")

plt.figure()
plt.plot(df["epoch"], df["train_loss_epoch"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Train Loss")
plt.title(f"Train Loss vs Epoch (0–{max_epoch})")
plt.grid(True)
plt.tight_layout()

out_path = OUT_DIR / "train_loss_epoch.png"
plt.savefig(out_path, dpi=300)
plt.show()   # biar langsung muncul
plt.close()

print("[DONE] train loss plot saved to:", out_path)
