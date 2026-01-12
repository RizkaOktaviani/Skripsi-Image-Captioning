import shutil
from pathlib import Path

SRC = Path("models/blip2_id_qlora_batch8/best_epoch50")
DST = Path("models/blip2_id_qlora_final")

if not SRC.exists():
    raise SystemExit(f"Sumber tidak ditemukan: {SRC}")

if DST.exists():
    print(f"[WARN] Folder {DST} sudah ada, akan ditimpa isinya.")
    shutil.rmtree(DST)

shutil.copytree(SRC, DST)
print(f"[DONE] copied best checkpoint from {SRC} → {DST}")
