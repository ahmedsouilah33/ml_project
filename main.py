import warnings
import argparse
import mlflow
import mlflow.sklearn
import os
import sqlite3

warnings.filterwarnings("ignore")

# Importer toutes les fonctions du pipeline
from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DB_PATH = os.getenv("DB_PATH", "mlflow.db")  # mlflow.db pour local, variable pour CI
##git
def init_db(path):
    """Crée la DB et les tables si elles n'existent pas."""
    conn = sqlite3.connect(path)
    cursor = conn.cursor()

    # Exemple de table pour MLflow (ajuster si besoin)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()

# Initialisation de la DB avant tout
init_db(DB_PATH)

# ============================
#   PIPELINE COMPLET
# ============================
def main_pipeline():
   ## mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
    # Configuration MLflow
   ## mlflow.set_tracking_uri("http://127.0.0.1:5050")
   # Configuration MLflow - utilise SQLite en CI, serveur HTTP en local
    if os.getenv("CI"):  # Détecte si on est dans GitHub Actions
        mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
        print("✅ MLflow configuré en mode CI (SQLite)")
    else:
        mlflow.set_tracking_uri("http://127.0.0.1:5050")
        print("✅ MLflow configuré en mode local (serveur HTTP)")
    
    mlflow.set_experiment("Loan_Prediction_KNN")
    mlflow.set_experiment("Loan_Prediction_KNN")

    # Start MLflow run
    with mlflow.start_run():

        train_path = "data/train.csv"
        test_path = "data/test.csv"

        print("=== Pipeline de Prédiction de Prêts - Modèle KNN ===\n")

        # --------------------------------
        # 1. Préparation des données
        # --------------------------------
        print("1. Préparation des données...")
        data = prepare_data(train_path, test_path)
        print(f"Shape X_train: {data['X_train'].shape}")
        print(f"Shape X_test: {data['X_test'].shape}")
        print(f"Shape X_final_test: {data['X_final_test'].shape}")
        print(f"Features utilisées: {list(data['X_train'].columns)}\n")

        mlflow.log_param("num_features", len(data["X_train"].columns))

        # --------------------------------
        # 2. Entraînement du modèle
        # --------------------------------
        print("2. Entraînement du modèle KNN...")
        k_value = 19
        model, scaler = train_model(
            data["X_train"],
            data["y_train"],
            n_neighbors=k_value,
        )
        mlflow.log_param("n_neighbors", k_value)
        print()

        # --------------------------------
        # 3. Évaluation
        # --------------------------------
        print("3. Évaluation du modèle...")
        results = evaluate_model(
            model,
            scaler,
            data["X_test"],
            data["y_test"],
        )
        accuracy = results["accuracy"]
        print(f"🎯 Accuracy du modèle : {accuracy:.4f}")

        mlflow.log_metric("accuracy", accuracy)
        print()

        # --------------------------------
        # 4. Prédictions finales
        # --------------------------------
        print("4. Prédictions sur les données de test...")
        final_predictions = predict(
            model,
            scaler,
            data["X_final_test"],
        )
        print(f"Nombre de prédictions: {len(final_predictions)}")
        print(f"Prêts approuvés: {sum(final_predictions == 1)}")
        print(f"Prêts refusés: {sum(final_predictions == 0)}\n")

        # --------------------------------
        # 5. Sauvegarde
        # --------------------------------
        print("5. Sauvegarde du modèle...")
        model_path = "knn_loan_model.pkl"
        save_model(
            model,
            scaler,
            model_path,
            trained_columns=data["X_train"].columns,
        )
        mlflow.log_artifact(model_path)
        print()

        # --------------------------------
        # 6. Test de chargement
        # --------------------------------
        print("6. Test de chargement du modèle...")
        loaded_model, loaded_scaler, trained_columns = load_model(model_path)
        test_predictions = predict(
            loaded_model,
            loaded_scaler,
            data["X_test"].head(),
        )
        print(f"Prédictions de test avec modèle chargé: {test_predictions}\n")

        mlflow.log_param("sample_predictions", test_predictions.tolist())

        print("=== Pipeline terminé avec succès — Run MLflow enregistré ===")


# ============================
#   ENTRY POINT
# ============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", action="store_true")

    args = parser.parse_args()

    # MODE TRAIN → PIPELINE COMPLET
    if args.train:
        print("=== Training KNN Model (mode --train) ===\n")
        main_pipeline()
        exit()

    # Aucun argument → pipeline complet
    main_pipeline()
