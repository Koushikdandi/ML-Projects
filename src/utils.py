import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def save_object(file_path, obj):
    """Save Python object as pickle file"""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise Exception(f"Error in saving object: {str(e)}")

def load_object(file_path):
    """Load Python object from pickle file"""
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise Exception(f"Error in loading object: {str(e)}")

def evaluate_models(X_train, y_train, X_test, y_test, models):
    report = {}
    trained_models = {}

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Average metrics across all target columns (macro = treats all equally)
            acc = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
            recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

            report[name] = {
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
            trained_models[name] = model

        except Exception as e:
            print(f"⚠️ Model {name} failed with error: {e}")

    return report, trained_models