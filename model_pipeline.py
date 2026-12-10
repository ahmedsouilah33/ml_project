import pickle
import warnings
import mlflow
import mlflow.sklearn

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")

# Préprocessing
target_encoder = {"Y": 1, "N": 0}
preprocessing_params = {}


# ---------------------------
#   PREPROCESSING
# ---------------------------
def encode_categorical_features(df, is_train=True):
    df_encoded = df.copy()

    if "Gender" in df_encoded.columns:
        mode_val = df_encoded["Gender"].mode()[0] if is_train else "Male"
        df_encoded["Male"] = (df_encoded["Gender"].fillna(mode_val) == "Male").astype(
            int
        )
        df_encoded.drop("Gender", axis=1, inplace=True)

    if "Married" in df_encoded.columns:
        mode_val = df_encoded["Married"].mode()[0] if is_train else "Yes"
        df_encoded["Married_Yes"] = (
            df_encoded["Married"].fillna(mode_val) == "Yes"
        ).astype(int)
        df_encoded.drop("Married", axis=1, inplace=True)

    if "Dependents" in df_encoded.columns:
        df_encoded["Dependents"] = (
            df_encoded["Dependents"]
            .fillna("0")
            .replace({"0": 0, "1": 1, "2": 2, "3+": 3})
            .astype(int)
        )

    if "Education" in df_encoded.columns:
        df_encoded["Education_Graduate"] = (
            df_encoded["Education"] == "Graduate"
        ).astype(int)
        df_encoded.drop("Education", axis=1, inplace=True)

    if "Self_Employed" in df_encoded.columns:
        mode_val = df_encoded["Self_Employed"].mode()[0] if is_train else "No"
        df_encoded["Self_Employed_Yes"] = (
            df_encoded["Self_Employed"].fillna(mode_val) == "Yes"
        ).astype(int)
        df_encoded.drop("Self_Employed", axis=1, inplace=True)

    if "Property_Area" in df_encoded.columns:
        df_encoded = pd.concat(
            [
                df_encoded,
                pd.get_dummies(df_encoded["Property_Area"], prefix="Property_Area"),
            ],
            axis=1,
        )
        df_encoded.drop("Property_Area", axis=1, inplace=True)

    if "Credit_History" in df_encoded.columns:
        mode_val = df_encoded["Credit_History"].mode()[0] if is_train else 1.0
        df_encoded["Credit_History"] = df_encoded["Credit_History"].fillna(mode_val)

    if "LoanAmount" in df_encoded.columns:
        df_encoded["LoanAmount"] = df_encoded["LoanAmount"].fillna(
            df_encoded["LoanAmount"].mean()
        )
        try:
            clip_val = preprocessing_params.get("loanamount_clip", None)
            if (not is_train) and (clip_val is not None):
                df_encoded["LoanAmount"] = df_encoded["LoanAmount"].clip(upper=clip_val)
        except Exception:
            pass

    if "Loan_Amount_Term" in df_encoded.columns:
        df_encoded.drop("Loan_Amount_Term", axis=1, inplace=True)

    return df_encoded


def handle_missing_values(df, is_train=True):
    df_clean = df.copy()
    if is_train:
        preprocessing_params["mean_LoanAmount"] = df_clean["LoanAmount"].mean()
        preprocessing_params["mode_Credit_History"] = df_clean["Credit_History"].mode()[
            0
        ]
    return df_clean


def preprocess_data(df, is_train=True):
    return handle_missing_values(encode_categorical_features(df, is_train), is_train)


def prepare_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train_processed = preprocess_data(train, is_train=True)
    test_processed = preprocess_data(test, is_train=False)

    try:
        preprocessing_params["loanamount_clip"] = train_processed["LoanAmount"].quantile(0.99)
    except Exception:
        preprocessing_params["loanamount_clip"] = None

    X = train_processed.drop(["Loan_ID", "Loan_Status"], axis=1, errors="ignore")
    y = train_processed["Loan_Status"].map(target_encoder)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_final_test": test_processed.drop(["Loan_ID"], axis=1, errors="ignore"),
        "test_ids": test_processed["Loan_ID"],
        "trained_columns": X.columns.tolist(),
    }


# ---------------------------
#     MODEL + MLflow
# ---------------------------
def train_model(X_train, y_train, n_neighbors=15):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train_scaled, y_train)
    return model, scaler


def evaluate_model(model, scaler, X_test, y_test):
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    return {"accuracy": accuracy, "predictions": y_pred}


def predict(model, scaler, X):
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    return predictions


def save_model(model, scaler, file_path="knn_loan_model.pkl", trained_columns=None):
    data = {
        "model": model,
        "scaler": scaler,
        "trained_columns": trained_columns,
        "preprocessing_params": preprocessing_params,
    }

    with open(file_path, "wb") as f:
        pickle.dump(data, f)

    return file_path


def create_submission(predictions, test_ids, file_name="submission.csv"):
    submission = pd.DataFrame({
        "Loan_ID": test_ids,
        "Loan_Status": ["Y" if p == 1 else "N" for p in predictions],
    })

    submission.to_csv(file_name, index=False)
    return file_name


def load_model(file_path="knn_loan_model.pkl"):
    """Charge un modèle KNN sauvegardé avec scaler et colonnes entraînées."""
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["scaler"], data["trained_columns"]


# ---------------------------
#     PIPELINE MLflow
# ---------------------------
def run_mlflow(train_path, test_path, n_neighbors=15):
    mlflow.set_experiment("Loan Prediction KNN")

    with mlflow.start_run():

        data = prepare_data(train_path, test_path)

        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        trained_columns = data["trained_columns"]

        # Log parameters preprocessing + model
        mlflow.log_param("n_neighbors", n_neighbors)
        mlflow.log_param("num_features", len(trained_columns))

        # Train
        model, scaler = train_model(X_train, y_train, n_neighbors=n_neighbors)

        # Eval
        results = evaluate_model(model, scaler, X_test, y_test)
        accuracy = results["accuracy"]
        mlflow.log_metric("accuracy", accuracy)

        # Save model
        model_path = save_model(model, scaler, trained_columns=trained_columns)
        mlflow.log_artifact(model_path)

        # Submission file
        predictions_final = predict(model, scaler, data["X_final_test"])
        submission_path = create_submission(predictions_final, data["test_ids"])
        mlflow.log_artifact(submission_path)

        print(f"MLflow Run Completed ✔ | Accuracy={accuracy:.4f}")


# ---------------------------
#       LANCEMENT
# ---------------------------
if __name__ == "__main__":
    run_mlflow("train.csv", "test.csv", n_neighbors=15)