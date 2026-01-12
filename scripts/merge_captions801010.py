import json
from pathlib import Path

# ====== SESUAIKAN DI SINI ======
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILES = [
    BASE_DIR / "data" / "labels" / "captions_bilingual.jsonl",
    BASE_DIR / "data" / "labels" / "captions_bilingual_test.jsonl",
    # kalau nanti ada file lain, tambah di sini
]

OUT_PATH = BASE_DIR / "data" / "labels" / "captions_bilingual_merged801010.jsonl"
# ===============================


def get_image_key(obj):
    """
    Normalisasi nama gambar jadi key unik:
    - coba 'image_path', 'image', 'file_name', 'image_id'
    - kalau berupa path panjang -> ambil nama filenya saja
    """
    img = (
        obj.get("image_path")
        or obj.get("image")
        or obj.get("file_name")
        or obj.get("image_id")
    )
    if not img:
        return None
    return Path(img).name  # contoh: 'xxx.jpg'


def main():
    seen = set()
    total_in = 0
    total_out = 0

    fout = OUT_PATH.open("w", encoding="utf-8")

    for in_path in INPUT_FILES:
        if not in_path.is_file():
            print(f"[SKIP] File tidak ditemukan: {in_path}")
            continue

        print(f"[LOAD] {in_path}")
        for line in in_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue

            total_in += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] JSON rusak, skip: {line[:80]}...")
                continue

            img_key = get_image_key(obj)
            if not img_key:
                print("[WARN] Tidak ketemu field image/image_path, skip satu baris")
                continue

            if img_key in seen:
                # sudah pernah masuk, SKIP duplikat
                continue

            seen.add(img_key)
            # kalau mau, bisa tulis ulang field image_path normal
            obj["image_path"] = obj.get("image_path") or obj.get("image") or img_key

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            total_out += 1

    fout.close()
    print("=== DONE MERGE ===")
    print("Total baris dibaca :", total_in)
    print("Total unik disimpan:", total_out)
    print("Output:", OUT_PATH)


if __name__ == "__main__":
    main()
