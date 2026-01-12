import pandas as pd

# --- PATH LENGKAP SESUAI STRUKTUR YANG ADA ---
file1 = "models/blip2_id_qlora_batch8/training_log.csv"
file2 = "models/blip2_id_qlora_batch8_resume/training_log_resume.csv"

# --- LOAD ---
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

print("Loaded:")
print("  df1:", file1, " →", len(df1), "rows")
print("  df2:", file2, " →", len(df2), "rows")

# --- gabung ---
df = pd.concat([df1, df2], ignore_index=True)

# --- urutkan berdasarkan epoch ---
df = df.sort_values(by="epoch").reset_index(drop=True)

# --- simpan ---
out = "models/training_log_merged.csv"
df.to_csv(out, index=False, encoding="utf-8")

print("[DONE] merged saved to:", out)
print(df.tail(10))
