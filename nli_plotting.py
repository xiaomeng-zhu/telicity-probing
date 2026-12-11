import pandas as pd
import matplotlib.pyplot as plt

pretrained = pd.read_csv(
    "results/layerwise_summary_pretrained.csv"
)

random = pd.read_csv(
    "results/layerwise_summary_randomInit.csv"
)

plt.figure(figsize=(9, 5))

plt.errorbar(
    pretrained["layer"],
    pretrained["mean_accuracy"],
    yerr=pretrained["std_accuracy"],
    marker="o",
    capsize=3,
    label="Pretrained GPT-2"
)

plt.errorbar(
    random["layer"],
    random["mean_accuracy"],
    yerr=random["std_accuracy"],
    marker="s",
    capsize=3,
    label="Randomly initialized GPT-2"
)

plt.axhline(
    y=0.725,
    linestyle="--",
    color="gray",
    label="Length baseline"
)

plt.axhline(
    y=0.5,
    linestyle=":",
    color="black",
    label="Chance"
)

plt.xlabel("Layer")
plt.ylabel("Classification Accuracy")
plt.title("Layer-wise Probing of Aspectual Entailment")

plt.xticks(range(13))
plt.ylim(0.4, 1.0)

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/pretrained_vs_random.png",
    dpi=300
)

plt.show()