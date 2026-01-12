import random
from pathlib import Path
random.seed(42)

IMG_DIR = Path("data/cleaned_images")
paths = [str(p) for p in IMG_DIR.glob("*.jpg")]
random.shuffle(paths)

n = len(paths)
n_train = int(0.8*n)
n_val   = int(0.1*n)

splits = Path("data/splits"); splits.mkdir(parents=True, exist_ok=True)
open(splits/"train.txt","w").write("\n".join(paths[:n_train]))
open(splits/"val.txt","w").write("\n".join(paths[n_train:n_train+n_val]))
open(splits/"test.txt","w").write("\n".join(paths[n_train+n_val:]))

print("Total:", n, "| Train/Val/Test:", n_train, n_val, n - n_train - n_val)
