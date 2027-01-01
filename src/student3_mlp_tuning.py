
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from shared_utils import (
    load_dataset,
    get_holdout_split,
    build_preprocessor,
    evaluate_cv,
    RANDOM_STATE,
)

# Dataset for our first tuning experiment
dataset_name = "phiusiil"

# Load dataset
X, y, num_cols, cat_cols = load_dataset(dataset_name)

# Use training data only for hyperparameter tuning
X_train, X_test, y_train, y_test = get_holdout_split(X, y)

# Hyperparameters to compare
hidden_layers = [(16,), (32,), (64,)]
alpha_values = [0.0001, 0.01]

all_results = []

# Test each combination
for layers in hidden_layers:
    for alpha in alpha_values:

        print(f"\nTesting layers={layers}, alpha={alpha}")

        preprocessor = build_preprocessor(
            num_cols,
            cat_cols,
            dataset_name=dataset_name,
            scaler="standard",
        )

        mlp = MLPClassifier(
            hidden_layer_sizes=layers,
            alpha=alpha,
            max_iter=500,
            random_state=RANDOM_STATE,
        )

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", mlp),
        ])

        cv_results = evaluate_cv(
            pipeline, X_train, y_train
        )

        row = {
            "dataset": dataset_name,
            "hidden_layers": str(layers),
            "alpha": alpha,
            **cv_results,
        }

        all_results.append(row)

# Create a results table
df = pd.DataFrame(all_results)

# Sort by cross-validation macro F1
df = df.sort_values(
    "f1_macro_mean",
    ascending=False
)

print("\nMLP Hyperparameter Comparison:")
print(
    df[
        [
            "hidden_layers",
            "alpha",
            "accuracy_mean",
            "f1_macro_mean",
            "fit_time_sec_mean",
        ]
    ].to_string(index=False)
)

# Save results
output_file = "results/student3_mlp_tuning_phiusiil.csv"

df.to_csv(output_file, index=False)

print(f"\nResults saved to: {output_file}")
