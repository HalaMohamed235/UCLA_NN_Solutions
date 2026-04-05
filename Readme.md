# UCLA Admission Prediction (Neural Networks)

## Project Overview
This project focuses on predicting the probability of a student's admission into the University of California, Los Angeles (UCLA) for Master's programs. 
As global competition for higher education increases, this tool helps students shortlist universities by providing a data-driven estimate of their acceptance chances.

The solution uses a **Neural Network classification model** to determine if a student's profile meets the admission criteria, refactored from a Jupyter Notebook into a modular, production-ready Streamlit application.

## Live Demo
https://hala-ucla-nn-solutions.streamlit.app/

## Features
- **Deep Learning Classification**: Utilizes an Artificial Neural Network (ANN) to predict admission status.
- **High Accuracy**: Optimized to meet a success criterion of 90% accuracy or above.
- **Model Persistence**: Neural network weights and architecture are saved and loaded via pickle for fast inference.
- **Interactive Dashboard**: A Streamlit-based UI where students can input their academic profiles.
- **Modular Framework**: Clear separation of concerns between data ingestion, model training, and prediction logic.

## Folder Structure
```text
UCLA_Neural_Networks_Solution/
├── app/
│   └── app.py              # Main Streamlit interface
├── data/
│   └── admission.csv       # Dataset containing student profiles
├── logs/
│   └── app.log             # Logs for model loading and error tracking
├── models/
│   └── admission_model.pkl # Serialized Neural Network model
├── src/
│   ├── __init__.py
│   ├── train_model.py      # ANN architecture and training script
│   └── predict_model.py    # Inference functions for the Streamlit app
├── requirements.txt        # Dependencies 
└── README.md               # Project documentation
```

## Input Features
The model evaluates candidate profiles based on several key academic indicators:
- **GRE Score**: Graduate Record Examination scores.
- **TOEFL Score**: Test of English as a Foreign Language scores.
- **University Rating**: Rating of the undergraduate institution.
- **SOP & LOR**: Strength of Statement of Purpose and Letter of Recommendation.
- **CGPA**: Undergraduate Cumulative Grade Point Average.
- **Research**: Research experience (Binary: Yes/No).

## Installation & Usage

1. Clone the Repository:
   git clone https://github.com/HalaMohamed235/UCLA_NN_Solutions/
   cd UCLA_Neural_Networks_Solution

2. Install Dependencies:
   pip install -r requirements.txt

3. Run the App Locally:
   streamlit run app/app.py

## Implementation Details
- **Architecture**: The model is built using a multi-layer Neural Network designed for binary classification.
- **Performance**: The training script includes evaluation metrics to ensure the model hits the 90%+ accuracy threshold required for the project.
- **Logging**: The application utilizes a custom logging setup to monitor prediction performance and handle runtime exceptions robustly.