
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from shared_utils import (
    load_dataset,
    load_kaggle_test,
    build_preprocessor,
    save_kaggle_submission,
    RANDOM_STATE,
)

# Best configurations from cross-validation
configurations = {
    "municipality_growth": {
        "layers": (32,),
        "alpha": 0.01,
    },
    "venue_types": {
        "layers": (16,),
        "alpha": 0.01,
    },
}

for dataset_name, config in configurations.items():

    print(f"\nPreparing Kaggle predictions: {dataset_name}")

    # Load all available labeled training data
    X, y, num_cols, cat_cols = load_dataset(dataset_name)

    # Load the separate unlabeled Kaggle test data
    X_test, ids, id_col = load_kaggle_test(
        dataset_name, num_cols, cat_cols
    )

    # Create preprocessing
    preprocessor = build_preprocessor(
        num_cols,
        cat_cols,
        dataset_name=dataset_name,
        scaler="standard",
    )

    # Create MLP with selected hyperparameters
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

    # Train on the complete labeled dataset
    pipeline.fit(X, y)

    # Predict the unseen Kaggle test labels
    predictions = pipeline.predict(X_test)

    # Save predictions in Kaggle submission format
    filename = f"mlp_{dataset_name}_submission.csv"

    save_kaggle_submission(
        ids,
        predictions,
        filename=filename,
        id_col_name=id_col,
        target_col_name="class",
    )

    print("Predictions generated:", len(predictions))

print("\nBoth MLP Kaggle prediction files are ready!")
