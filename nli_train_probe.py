import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# Load cached representations
MODEL_TYPE = "pretrained"

if MODEL_TYPE == "pretrained":
    data = np.load("representations/gpt2_pretrained.npz")
elif MODEL_TYPE == "randomInit":
    data = np.load("representations/gpt2_random_seed42.npz")

X = data["X"]
y = data["y"]
verbs = data["verbs"]
ids = data["ids"]

# Create cross-validation splits
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(
    cv.split(X, y, groups=verbs)
)

# Store results
results = []
all_predictions = []

# Train an independent probe for each layer
for layer in range(X.shape[1]):

    X_layer = X[:, layer, :]

    for fold, (train_idx, test_idx) in enumerate(splits):

        # Verify no verb overlap
        assert set(verbs[train_idx]).isdisjoint(
            set(verbs[test_idx])
        )

        # Split representations
        X_train = X_layer[train_idx]
        X_test = X_layer[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        assert len(np.unique(y_train)) == 2
        assert len(np.unique(y_test)) == 2

        # Initialize linear probe
        classifier = LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=42
        )

        # Train classifier
        classifier.fit(X_train, y_train)

        # Predict held-out examples
        predictions = classifier.predict(X_test)

        # Evaluate
        accuracy = accuracy_score(
            y_test, predictions
        )

        balanced_acc = balanced_accuracy_score(
            y_test, predictions
        )

        f1 = f1_score(
            y_test, predictions,
            average="macro"
        )

        results.append({
            "layer": layer,
            "fold": fold,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "macro_f1": f1
        })

        # Save individual predictions
        for idx, pred in zip(test_idx, predictions):
            all_predictions.append({
                "id": ids[idx],
                "verb": verbs[idx],
                "layer": layer,
                "fold": fold,
                "gold": int(y[idx]),
                "prediction": int(pred)
            })

# Save results
Path("results").mkdir(exist_ok=True)

results_df = pd.DataFrame(results)
predictions_df = pd.DataFrame(all_predictions)

results_df.to_csv(
    f"results/probe_results_{MODEL_TYPE}.csv",
    index=False
)

predictions_df.to_csv(
    f"results/probe_predictions_{MODEL_TYPE}.csv",
    index=False
)

# Aggregate across folds
summary = results_df.groupby("layer").agg(
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std"),
    mean_balanced_accuracy=("balanced_accuracy", "mean"),
    mean_f1=("macro_f1", "mean")
)

print(summary.round(4))

summary.to_csv(f"results/layerwise_summary_{MODEL_TYPE}.csv")