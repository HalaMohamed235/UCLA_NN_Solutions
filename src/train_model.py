#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import pickle
import logging
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ---------------- LOGGING ----------------
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------------- MAIN PIPELINE ----------------
def train_pipeline():
    try:
        # Load data
        df = pd.read_csv("data/Admission.csv")
        logging.info("Data loaded successfully.")

        # Convert target to classification
        df['Admit_Chance'] = (df['Admit_Chance'] >= 0.8).astype(int)

        # Drop unnecessary column
        df.drop('Serial_No', axis=1, inplace=True)

        # Convert categorical
        df['University_Rating'] = df['University_Rating'].astype('object')
        df['Research'] = df['Research'].astype('object')

        # One-hot encoding
        df = pd.get_dummies(df,
                            columns=['University_Rating', 'Research'],
                            dtype=int)

        logging.info("Preprocessing completed.")

        # Split
        X = df.drop("Admit_Chance", axis=1)
        y = df["Admit_Chance"]

        xtrain, xtest, ytrain, ytest = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=123
        )

        # Scaling
        scaler = MinMaxScaler()
        xtrain_scaled = scaler.fit_transform(xtrain)
        xtest_scaled = scaler.transform(xtest)

        logging.info("Data split and scaled.")

        # Model
        model = MLPClassifier(
            hidden_layer_sizes=(3),
            batch_size=50,
            max_iter=200,
            random_state=123,
            activation='tanh'
        )

        model.fit(xtrain_scaled, ytrain)

        # Evaluation
        ypred = model.predict(xtest_scaled)
        acc = accuracy_score(ytest, ypred)

        logging.info(f"Model trained successfully. Accuracy: {acc}")

        # Save model
        os.makedirs("models", exist_ok=True)

        with open("models/admission_model.pkl", "wb") as f:
            pickle.dump({
                "model": model,
                "scaler": scaler,
                "features": X.columns.tolist()
            }, f)

        logging.info("Model saved successfully.")

    except Exception as e:
        logging.critical(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    train_pipeline()