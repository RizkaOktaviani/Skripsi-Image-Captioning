import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Path log training — ganti sesuai model mana yang dianalisis
LOG_CSV = Path("models/blip2_en_qlora_8020/training_log.csv")
# LOG_CSV = Path("models/blip2_en_qlora/training_log.csv")

OUT_DIR = Path("plots8020")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================================
# 1) BACA LOG & URUTKAN
# ======================================================================
df = pd.read_csv(LOG_CSV)
df = df.sort_values(["epoch", "global_step"]).reset_index(drop=True)

print("=== HEAD DATAFRAME (LOG MENTAH) ===")
print(df.head(), "\n")

max_epoch = int(df["epoch"].max())

# ======================================================================
# 2) PLOT-PLOT KURVA
# ======================================================================

# 1) Val loss vs epoch
plt.figure()
plt.plot(df["epoch"], df["val_loss"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title(f"Validation Loss vs Epoch (0–{max_epoch})")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "val_loss_epoch.png", dpi=300)
plt.close()

# 2) Val token accuracy
plt.figure()
plt.plot(df["epoch"], df["val_token_acc"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Validation Token Accuracy")
plt.title(f"Validation Token Accuracy vs Epoch (0–{max_epoch})")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "val_token_acc_epoch.png", dpi=300)
plt.close()

# 3) Train vs Val Loss
plt.figure()
plt.plot(df["epoch"], df["train_loss_epoch"], marker="o", label="Train Loss")
plt.plot(df["epoch"], df["val_loss"], marker="o", label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Train vs Validation Loss (0–{max_epoch})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "train_vs_val_loss_epoch.png", dpi=300)
plt.close()

# ======================================================================
# 3) RINGKASAN PER EPOCH + BEST EPOCH
# ======================================================================

epoch_stats = (
    df.dropna(subset=["val_loss"])
      .groupby("epoch", as_index=False)
      .agg({
          "global_step": "max",
          "train_loss_epoch": "mean",
          "train_token_acc": "max",
          "val_loss": "min",
          "val_token_acc": "max",
      })
)

print("=== RINGKASAN PER EPOCH (awal) ===")
print(epoch_stats.head(15), "\n")

epoch_stats_no0 = epoch_stats[epoch_stats["epoch"] >= 1].copy()
best_idx = epoch_stats_no0["val_loss"].idxmin()
best_row = epoch_stats_no0.loc[best_idx]

print("=== EPOCH TERBAIK BERDASARKAN VAL_LOSS ===")
print(best_row, "\n")
print(f"Rekomendasi model terbaik: epoch {int(best_row['epoch'])}")

# ======================================================================
# 4) RINGKASAN CHECKPOINT TIAP 5 EPOCH
# ======================================================================

epochs_interest = list(range(5, max_epoch + 1, 5))  # otomatis 5,10,15,20,...

table_df = (
    epoch_stats[epoch_stats["epoch"].isin(epochs_interest)][[
        "epoch",
        "global_step",
        "train_loss_epoch",
        "train_token_acc",
        "val_loss",
        "val_token_acc",
    ]]
    .sort_values("epoch")
)

summary_csv = OUT_DIR / "epoch_checkpoint_summary_every5.csv"
table_df.to_csv(summary_csv, index=False, encoding="utf-8")

print("=== RINGKASAN CHECKPOINT TIAP 5 EPOCH ===")
print(table_df.to_string(index=False))
print("\n[DONE] plots saved in:", OUT_DIR)
print("[DONE] summary table:", summary_csv)
