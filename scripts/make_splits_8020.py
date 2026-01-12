import random
from pathlib import Path
random.seed(42)

IMG_DIR = Path("data/cleaned_images")
paths = [str(p) for p in IMG_DIR.glob("*.jpg")]
random.shuffle(paths)

n = len(paths)
n_train = int(0.8 * n)

# 80% train, 20% test
train_paths = paths[:n_train]
test_paths  = paths[n_train:]

# Output folder
splits = Path("data/splits8020")
splits.mkdir(parents=True, exist_ok=True)

# Write files
open(splits/"train.txt", "w").write("\n".join(train_paths))
open(splits/"test.txt",  "w").write("\n".join(test_paths))

print("Total:", n, "| Train/Test:", len(train_paths), len(test_paths))
twest