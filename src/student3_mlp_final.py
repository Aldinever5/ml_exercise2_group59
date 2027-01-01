
import pandas as pd
from pathlib import Path

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from shared_utils import (
    load_dataset,
    get_holdout_split,
    build_preprocessor,
    evaluate_holdout,
    RANDOM_STATE,
)

# Best configurations selected using cross-validation
configurations = {
    "municipality_growth": {
        "layers": (32,),
        "alpha": 0.01,
    },
    "ai4i2020": {
        "layers": (64,),
        "alpha": 0.01,
    },
    "venue_types": {
        "layers": (16,),
        "alpha": 0.01,
    },
    "phiusiil": {
        "layers": (16,),
        "alpha": 0.0001,
    },
}

all_results = []

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# Evaluate each selected MLP configuration
for dataset_name, config in configurations.items():

    print(f"\nEvaluating: {dataset_name}")

    X, y, num_cols, cat_cols = load_dataset(dataset_name)

    X_train, X_test, y_train, y_test = get_holdout_split(X, y)

    preprocessor = build_preprocessor(
        num_cols,
        cat_cols,
        dataset_name=dataset_name,
        scaler="standard",
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=config["layers"],
        alpha=config["alpha"],
        max_iter=500,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", mlp),
    ])

    results = evaluate_holdout(
        pipeline, X_train, y_train, X_test, y_test
    )

    row = {
        "dataset": dataset_name,
        "hidden_layers": str(config["layers"]),
        "alpha": config["alpha"],
        **results,
    }

    all_results.append(row)

    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['f1_macro']:.4f}")

# Save final comparison table
df = pd.DataFrame(all_results)

output_file = results_dir / "student3_mlp_final_holdout.csv"

df.to_csv(output_file, index=False)

print("\nFINAL MLP RESULTS:")
print(
    df[
        [
            "dataset",
            "hidden_layers",
            "alpha",
            "accuracy",
            "f1_macro",
            "fit_time_sec",
        ]
    ].to_string(index=False)
)

print(f"\nResults saved to: {output_file}")
