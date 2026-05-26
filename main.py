import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from train import (
    split_features_target,
    create_preprocessor,
    get_models,
    train_models
)


# ============================================
# TRAIN PIPELINE
# ============================================

def run_training(df, target_column):

    # FEATURES AND TARGET

    X, y = split_features_target(
        df,
        target_column
    )

    # PREPROCESSOR

    preprocessor = create_preprocessor(X)

    # TRAIN TEST SPLIT

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # MODELS

    models = get_models()

    # TRAINING

    trained_models = train_models(
        models,
        preprocessor,
        X_train,
        y_train
    )

    # ============================================
    # EVALUATION
    # ============================================

    results = []

    for name, model in trained_models.items():

        y_pred = model.predict(X_test)

        r2 = r2_score(
            y_test,
            y_pred
        )

        rmse = (
            mean_squared_error(
                y_test,
                y_pred
            ) ** 0.5
        )

        results.append({

            "Model": name,

            "R2 Score": round(r2, 4),

            "RMSE": round(rmse, 2)
        })

    results_df = pd.DataFrame(results)

    # ============================================
    # BEST MODEL
    # ============================================

    best_model_name = results_df.sort_values(
        by="R2 Score",
        ascending=False
    ).iloc[0]["Model"]

    best_model = trained_models[
        best_model_name
    ]

    # ============================================
    # SAVE MODEL
    # ============================================

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    return (
        best_model,
        results_df,
        X
    )