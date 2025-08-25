import os
import sys
import numpy as np
from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.multiclass import OneVsRestClassifier

from src.utils import save_object, evaluate_models
from src.exception import CustomException


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array, target_columns):
        try:
            # Features = all cols except last N target columns
            X_train = train_array[:, :-len(target_columns)]
            y_train = train_array[:, -len(target_columns):]

            X_test = test_array[:, :-len(target_columns)]
            y_test = test_array[:, -len(target_columns):]

            # 🔥 Multi-output wrapper
            from sklearn.multioutput import MultiOutputClassifier

            models = {
                "Logistic Regression": MultiOutputClassifier(LogisticRegression(max_iter=1000)),
                "Decision Tree": MultiOutputClassifier(DecisionTreeClassifier()),
                "Random Forest": MultiOutputClassifier(RandomForestClassifier()),
                "Gradient Boosting": MultiOutputClassifier(GradientBoostingClassifier()),
                "SVM": MultiOutputClassifier(SVC()),
                "XGBoost": MultiOutputClassifier(XGBClassifier(eval_metric="mlogloss")),
            }

            model_report, trained_models = evaluate_models(
                X_train, y_train, X_test, y_test, models
            )

            best_model_name = max(model_report, key=lambda name: model_report[name]["accuracy"])
            best_model = trained_models[best_model_name]
            best_score = model_report[best_model_name]["accuracy"]

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            return model_report, best_model_name, best_score

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Example test run with dummy data (replace with real pipeline output)
    num_features = 22
    num_targets = 11

    train_array = np.random.rand(100, num_features + num_targets)
    train_array[:, -num_targets:] = np.random.randint(0, 2, size=(100, num_targets))

    test_array = np.random.rand(20, num_features + num_targets)
    test_array[:, -num_targets:] = np.random.randint(0, 2, size=(20, num_targets))

    target_columns = [f"disease_{i}" for i in range(num_targets)]

    trainer = ModelTrainer()
    trainer.initiate_model_trainer(train_array, test_array, target_columns)
