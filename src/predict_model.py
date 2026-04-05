import pickle
import logging
import numpy as np

def load_model(path="models/admission_model.pkl"):
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)

        logging.info("Model loaded successfully.")
        return data["model"], data["scaler"], data["features"]

    except Exception as e:
        logging.error(f"Error loading model: {e}")
        raise


def make_prediction(model, scaler, features, input_dict):
    try:
        import pandas as pd

        # Convert to DataFrame
        input_df = pd.DataFrame([input_dict])

        # Align with training columns
        input_df = input_df.reindex(columns=features, fill_value=0)

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)

        return prediction

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        raise