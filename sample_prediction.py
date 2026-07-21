"""Demonstrate the saved model with a fictional encoded survey record."""

from src.predict import predict_record


FICTIONAL_RECORD = {
    "HighBP": 1,
    "HighChol": 1,
    "CholCheck": 1,
    "BMI": 32,
    "Smoker": 0,
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 1,
    "Fruits": 1,
    "Veggies": 1,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 3,
    "MentHlth": 2,
    "PhysHlth": 3,
    "DiffWalk": 0,
    "Sex": 0,
    "Age": 8,
    "Education": 5,
    "Income": 6,
}


if __name__ == "__main__":
    result = predict_record(FICTIONAL_RECORD)
    print("Fictional-record model output")
    print(f"Predicted class at threshold 0.5: {result['predicted_class_at_0_5']}")
    print(f"Model probability: {result['model_probability']:.3f}")
    print(result["disclaimer"])

