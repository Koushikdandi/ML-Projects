class PredictPipeline:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

        # Load trained model & preprocessor
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        with open(self.preprocessor_path, "rb") as f:
            self.preprocessor = pickle.load(f)

        # Disease-specific recommendations
        self.recommendations = {
            "HeartDisease": "Reduce salt intake, exercise regularly, and avoid smoking.",
            "Diabetes": "Monitor blood sugar levels, eat a balanced diet, and maintain a healthy weight.",
            "Hypertension": "Stay hydrated, reduce stress, and avoid excessive salt.",
            "Asthma": "Avoid allergens, keep an inhaler handy, and monitor air quality.",
            "KidneyDisease": "Stay hydrated and avoid excessive salt/protein.",
            "LiverDisease": "Avoid alcohol, eat liver-friendly foods, and maintain a healthy weight.",
            "Cancer": "Maintain a healthy lifestyle, avoid tobacco, and go for regular screenings.",
            "Obesity": "Follow a balanced diet and engage in regular physical activity.",
            "Arthritis": "Do light exercises, maintain joint mobility, and avoid excessive strain.",
            "COPD": "Avoid smoking, stay away from pollutants, and do breathing exercises.",
            "MentalHealthIssue": "Practice stress management, meditation, or seek counseling.",
        }

    def predict(self, features: dict):
        df = pd.DataFrame([features])  
        transformed = self.preprocessor.transform(df)  
        preds = self.model.predict(transformed)        

        target_columns = [
            "HeartDisease", "Diabetes", "Hypertension", "Asthma",
            "KidneyDisease", "LiverDisease", "Cancer", "Obesity",
            "Arthritis", "COPD", "MentalHealthIssue"
        ]

        results = {col: int(preds[0][i]) for i, col in enumerate(target_columns)}

        # Generate only relevant recommendations
        high_risk_recommendations = [
            self.recommendations[disease] for disease, risk in results.items() if risk == 1
        ]

        return results, high_risk_recommendations
