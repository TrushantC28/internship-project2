# src/model.py
# Trains multiple classifiers and picks the best one

import joblib
import os
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

MODELS = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        verbosity=0,
        use_label_encoder=False,
        eval_metric='mlogloss'
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=7
    )
}

def train_all_models(X_train, y_train, X_test, y_test,
                     log_path='logs/training_log.txt'):
    """Train all classifiers, log results, return best model"""
    os.makedirs('logs', exist_ok=True)
    results = {}

    with open(log_path, 'w') as log:
        log.write("=== CAR EVALUATION TRAINING LOG ===\n\n")

        for name, model in MODELS.items():
            print(f"\nTraining: {name}...")
            start = time.time()

            model.fit(X_train, y_train)
            y_pred    = model.predict(X_test)
            accuracy  = accuracy_score(y_test, y_pred)
            elapsed   = time.time() - start

            results[name] = {
                'model'   : model,
                'y_pred'  : y_pred,
                'accuracy': round(accuracy * 100, 2)
            }

            line = f"{name}: Accuracy={accuracy*100:.2f}%, Time={elapsed:.1f}s"
            print(line)
            log.write(line + "\n")

    # Pick best model by highest accuracy
    best_name = max(results, key=lambda k: results[k]['accuracy'])
    print(f"\n✅ Best Model: {best_name} "
          f"(Accuracy={results[best_name]['accuracy']}%)")

    return best_name, results

def save_best_model(model, path='models/best_model.pkl'):
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")