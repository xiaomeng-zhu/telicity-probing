import torch
import numpy as np
import pandas as pd

from transformers import AutoTokenizer, AutoModel, AutoConfig
from tqdm import tqdm
from pathlib import Path

# Configuration
MODEL_NAME = "gpt2"
MODEL_TYPE = "randomInit"  # "pretrained" or "randomInit"
RANDOM_SEED = 42
DATA_PATH = "imperfectiveNLI_processed.json"

# Load dataset
df = pd.read_json(DATA_PATH)

# Select device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model
if MODEL_TYPE == "pretrained":
    model = AutoModel.from_pretrained(MODEL_NAME)
    print("Using pretrained GPT-2")
elif MODEL_TYPE == "randomInit":
    torch.manual_seed(RANDOM_SEED)
    config = AutoConfig.from_pretrained(MODEL_NAME)
    model = AutoModel.from_config(config)
    print(f"Using randomly initialized GPT-2 (seed={RANDOM_SEED})")
else:
    raise ValueError(f"Unknown model type: {MODEL_TYPE}")

model.to(device)
model.eval()
model.requires_grad_(False)

# Extract representations
representations = []

with torch.no_grad():
    for _, row in tqdm(df.iterrows(), total=len(df)):

        text = (
            row["premise"]
            + tokenizer.eos_token
            + row["hypothesis"]
            + tokenizer.eos_token
        )

        inputs = tokenizer(
            text,
            return_tensors="pt"
        ).to(device)

        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=False
        )

        # Extract last-token representation
        # from every hidden-state level
        hidden_states = torch.stack([
            layer[0, -1, :]
            for layer in outputs.hidden_states
        ])


        representations.append(
            hidden_states.cpu().numpy()
        )

# Stack all examples
X = np.stack(representations)

# Classification labels
y = df["entailment"].to_numpy(dtype=int)

# Save representations and metadata
Path("representations").mkdir(exist_ok=True)

# Determine output filename
if MODEL_TYPE == "pretrained":
    output_path = f"representations/{MODEL_NAME}_pretrained.npz"
else:
    output_path = (
        f"representations/{MODEL_NAME}_random_seed{RANDOM_SEED}.npz"
    )

# Save representations and metadata
np.savez(
    output_path,
    X=X,
    y=y,
    ids=df["id"].to_numpy(dtype=str),
    verbs=df["verb"].to_numpy(dtype=str)
)

print("Representation shape:", X.shape)
print("Label shape:", y.shape)