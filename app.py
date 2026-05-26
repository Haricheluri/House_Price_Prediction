import streamlit as st
import pandas as pd
import joblib

from main import run_training


# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="House Price Prediction",
    layout="centered"
)

# ============================================
# TITLE
# ============================================

st.title("House Price Prediction")

# ============================================
# SESSION STATE
# ============================================

if "model" not in st.session_state:
    st.session_state.model = None

if "X" not in st.session_state:
    st.session_state.X = None


# ============================================
# FILE UPLOAD
# ============================================

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# ============================================
# DATASET
# ============================================

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # TARGET COLUMN

    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

    # ============================================
    # TRAIN BUTTON
    # ============================================

    if st.button("Train Models"):

        with st.spinner("Training Models..."):

            best_model, results_df, X = run_training(
                df,
                target_column
            )

            # SAVE SESSION

            st.session_state.model = best_model

            st.session_state.X = X

            # SHOW RESULTS

            st.success(
                "Training Completed"
            )

            st.subheader(
                "Model Evaluation"
            )

            st.dataframe(results_df)

# ============================================
# PREDICTION SECTION
# ============================================

if st.session_state.model is not None:

    st.subheader(
        "Predict House Price"
    )

    X = st.session_state.X

    input_data = {}

    for column in X.columns:

        # CATEGORICAL

        if X[column].dtype == "object":

            input_data[column] = st.selectbox(
                f"{column}",
                X[column].unique(),
                key=column
            )

        # NUMERICAL

        else:

            input_data[column] = st.number_input(
                f"{column}",
                value=float(X[column].mean()),
                key=column
            )

    # ============================================
    # PREDICT BUTTON
    # ============================================

    if st.button("Predict Price"):

        input_df = pd.DataFrame(
            [input_data]
        )

        prediction = (
            st.session_state.model.predict(
                input_df
            )
        )

        st.success(
            f"Predicted Price: ₹ {prediction[0]:,.2f}"
        )