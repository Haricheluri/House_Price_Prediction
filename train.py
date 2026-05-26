import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder
)

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor
)

from xgboost import XGBRegressor


# ============================================
# SPLIT FEATURES AND TARGET
# ============================================

def split_features_target(df, target_column):

    X = df.drop(columns=[target_column])

    y = df[target_column]

    return X, y


# ============================================
# PREPROCESSOR
# ============================================

def create_preprocessor(X):

    cat_cols = X.select_dtypes(
        include='object'
    ).columns

    num_cols = X.select_dtypes(
        exclude='object'
    ).columns

    preprocessor = ColumnTransformer([

        ('num', StandardScaler(), num_cols),

        ('cat', OrdinalEncoder(), cat_cols)

    ])

    return preprocessor


# ============================================
# MODELS
# ============================================

def get_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
    }

    return models


# ============================================
# TRAIN MODELS
# ============================================

def train_models(
    models,
    preprocessor,
    X_train,
    y_train
):

    trained_models = {}

    for name, algo in models.items():

        pipeline = Pipeline([

            ('preprocessing', preprocessor),

            ('model', algo)

        ])

        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

    return trained_models