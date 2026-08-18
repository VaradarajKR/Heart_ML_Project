import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Machine Learning Model Evaluation",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Machine Learning Model Evaluation")

st.write(
    "Upload your test dataset and evaluate the performance "
    "of the available machine learning models."
)

# --------------------------------------------------
# 1. Upload Dataset
# --------------------------------------------------

st.header("1. Upload Test Dataset")

uploaded_file = st.file_uploader(
    "Upload your test CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    st.success("Test dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(test_data.head())

    st.write("Rows:", test_data.shape[0])
    st.write("Columns:", test_data.shape[1])

    # --------------------------------------------------
    # 2. Select Target Column
    # --------------------------------------------------

    st.header("2. Select Target Column")

    target_column = st.selectbox(
        "Select the target column",
        test_data.columns
    )

    X_test = test_data.drop(columns=[target_column])
    y_test = test_data[target_column]

    # --------------------------------------------------
    # 3. Model Selection
    # --------------------------------------------------

    st.header("3. Select Model")

    model_name = st.selectbox(
        "Choose a machine learning model",
        [
            "Model 1",
            "Model 2",
            "Model 3"
        ]
    )

    # --------------------------------------------------
    # IMPORTANT:
    # Replace this section with your actual models
    # --------------------------------------------------

    if model_name == "Model 1":
        from model.model_1 import model
        selected_model = model

    elif model_name == "Model 2":
        from model.model_2 import model
        selected_model = model

    elif model_name == "Model 3":
        from model.model_3 import model
        selected_model = model

    # --------------------------------------------------
    # 4. Make Predictions
    # --------------------------------------------------

    if st.button("Evaluate Model"):

        try:

            y_pred = selected_model.predict(X_test)

            # --------------------------------------------------
            # 5. Evaluation Metrics
            # --------------------------------------------------

            st.header("4. Evaluation Metrics")

            accuracy = accuracy_score(y_test, y_pred)

            precision = precision_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                y_pred,
                average="weighted",
                zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{accuracy:.2%}")
            col2.metric("Precision", f"{precision:.2%}")
            col3.metric("Recall", f"{recall:.2%}")
            col4.metric("F1 Score", f"{f1:.2%}")

            # --------------------------------------------------
            # 6. Classification Report
            # --------------------------------------------------

            st.header("5. Classification Report")

            report = classification_report(
                y_test,
                y_pred,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(report_df)

            # --------------------------------------------------
            # 7. Confusion Matrix
            # --------------------------------------------------

            st.header("6. Confusion Matrix")

            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax
            )

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix - {model_name}")

            st.pyplot(fig)

        except Exception as e:

            st.error(
                f"An error occurred while evaluating the model: {e}"
            )