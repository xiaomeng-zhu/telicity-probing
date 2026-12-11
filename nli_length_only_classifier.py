from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_score
)
import pandas as pd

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

X = df[["total_length"]].to_numpy()
y = df["entailment"].to_numpy()
groups = df["verb"].to_numpy()

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(X, y, groups))

models = {
    "Raw length": LogisticRegression(max_iter=3000),

    "One-hot length": make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(max_iter=3000)
    )
}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=splits,
        scoring="accuracy"
    )

    print(name)
    print("Fold scores:", scores)
    print("Mean:", scores.mean())
    print("SD:", scores.std(ddof=1))