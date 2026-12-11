import pandas as pd
import matplotlib.pyplot as plt

from transformers import AutoTokenizer

df = pd.read_json(
    "imperfectiveNLI_processed.json"
)

tokenizer = AutoTokenizer.from_pretrained("gpt2")

df["premise_length"] = df["premise"].apply(
    lambda x: len(tokenizer.encode(x))
)

df["hypothesis_length"] = df["hypothesis"].apply(
    lambda x: len(tokenizer.encode(x))
)

df["total_length"] = (
    df["premise_length"]
    + df["hypothesis_length"]
    + 2
)

print(
    df.groupby("entailment")[
        [
            "premise_length",
            "hypothesis_length",
            "total_length"
        ]
    ].describe()
)

# Visualize length distributions
for label in [0, 1]:

    subset = df[df["entailment"] == label]

    plt.hist(
        subset["total_length"],
        bins=15,
        alpha=0.5,
        label=f"Label {label}"
    )

plt.xlabel("Number of tokens")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()