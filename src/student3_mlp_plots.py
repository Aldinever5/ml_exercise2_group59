
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project directories
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Four datasets
datasets = [
    "municipality_growth",
    "ai4i2020",
    "venue_types",
    "phiusiil",
]

# 1. Hyperparameter tuning plots
for dataset in datasets:

    filename = RESULTS / f"student3_mlp_tuning_{dataset}.csv"
    df = pd.read_csv(filename)

    fig, ax = plt.subplots(figsize=(8, 5))

    neurons = [16, 32, 64]
    alphas = [0.0001, 0.01]
    width = 0.35

    for j, alpha in enumerate(alphas):

        subset = df[df["alpha"].round(4) == alpha]
        scores = []

        for n in neurons:
            row = subset[
                subset["hidden_layers"] == f"({n},)"
            ]
            scores.append(
                row["f1_macro_mean"].iloc[0] * 100
            )

        positions = [
            i + (j - 0.5) * width
            for i in range(len(neurons))
        ]

        bars = ax.bar(
            positions,
            scores,
            width=width,
            label=f"alpha = {alpha}",
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(range(len(neurons)))
    ax.set_xticklabels(neurons)
    ax.set_xlabel("Number of hidden neurons")
    ax.set_ylabel("Cross-validation Macro F1 (%)")
    ax.set_title(f"MLP Hyperparameter Tuning - {dataset}")
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    output = FIGURES / f"mlp_tuning_{dataset}.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print("Saved:", output.name)

# 2. Final holdout comparison
df = pd.read_csv(
    RESULTS / "student3_mlp_final_holdout.csv"
)

fig, ax = plt.subplots(figsize=(10, 5))

positions = list(range(len(df)))
width = 0.35

accuracy = df["accuracy"] * 100
macro_f1 = df["f1_macro"] * 100

bars1 = ax.bar(
    [i - width / 2 for i in positions],
    accuracy,
    width,
    label="Accuracy",
)

bars2 = ax.bar(
    [i + width / 2 for i in positions],
    macro_f1,
    width,
    label="Macro F1",
)

ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=8)
ax.bar_label(bars2, fmt="%.2f", padding=3, fontsize=8)

ax.set_xticks(positions)
ax.set_xticklabels(df["dataset"], rotation=15)
ax.set_ylabel("Holdout Score (%)")
ax.set_title("MLP Final Holdout Performance")
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

output = FIGURES / "mlp_final_comparison.png"
fig.savefig(output, dpi=200)
plt.close(fig)

print("Saved:", output.name)
print("\nAll five MLP figures generated successfully!")

