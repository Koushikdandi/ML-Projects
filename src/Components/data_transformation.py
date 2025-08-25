import sys
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
import os

from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """
        This function is responsible for data transformation
        """
        try:
            # Numerical and categorical columns for your dataset
            numerical_columns = ["Age", "BMI", "GlucoseLevel", "CholesterolLevel"]

            categorical_columns = [
                "Sex", "Smoker", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
                "BloodPressure", "FamilyHistory"
            ]

            # Numerical pipeline
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Categorical pipeline
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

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