
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from shared_utils import (
    load_dataset,
    get_holdout_split,
    build_preprocessor,
    evaluate_holdout,
    evaluate_cv,
    RANDOM_STATE,
)

# 1. Select dataset
dataset_name = "phiusiil"

# 2. Load dataset
X, y, num_cols, cat_cols = load_dataset(dataset_name)



print("Dataset:", dataset_name)
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", y.unique())

# 3. Split training and testing data
X_train, X_test, y_train, y_test = get_holdout_split(X, y)

# 4. Prepare features
preprocessor = build_preprocessor(
    num_cols,
    cat_cols,
    dataset_name=dataset_name,
    scaler="standard"
)

# 5. Create MLP neural network
mlp = MLPClassifier(
    hidden_layer_sizes=(32,),
    max_iter=500,
    random_state=RANDOM_STATE
)

# 6. Combine preprocessing and classifier
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", mlp)
])

# 7. Holdout evaluation
results = evaluate_holdout(
    pipeline, X_train, y_train, X_test, y_test
)

print("\nMLP Holdout Results:")
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")


# 8. Cross-validation evaluation
cv_results = evaluate_cv(
    pipeline, X_train, y_train
)

print("\nMLP Cross-Validation Results:")
for metric, value in cv_results.items():
    print(f"{metric}: {value:.4f}")
