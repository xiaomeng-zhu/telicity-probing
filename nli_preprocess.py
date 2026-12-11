import json
import pandas as pd

# 1. Load original dataset
with open("imperfectiveNLI.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# 2. Keep only Groups C and D
df = df[df["id"].str.startswith(("C_", "D_"))].copy()

# 3. Convert original labels to binary entailment labels
label_map = {
    "True": 1,
    "False": 0,
    "Unknown": 0
}

df["entailment"] = df["label"].map(label_map)

# 4. Validate labels
assert df["entailment"].notna().all()

df["entailment"] = df["entailment"].astype(int)

# 5. Reset index
df = df.reset_index(drop=True)

# 6. Inspect processed dataset
print(df.head())
print("Dataset size:", len(df))
print("Label distribution:")
print(df["entailment"].value_counts())

# 7. Save processed dataset
df.to_json(
    "imperfectiveNLI_processed.json",
    orient="records",
    indent=2,
    force_ascii=False
)