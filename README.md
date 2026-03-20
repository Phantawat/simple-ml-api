# Simple ML API

This repository is based on the tutorial from DataCamp: [Machine Learning Models as APIs in Python](https://www.datacamp.com/tutorial/machine-learning-models-api-python). It demonstrates how to serve machine learning models using Flask.

## Features

This project provides a simple Flask API with a web-based UI for training and making predictions on the Titanic survival dataset. It supports both **Logistic Regression** (using scikit-learn) and a **Neural Network** (using Keras/TensorFlow).

### Endpoints
- **GET `/`**: Opens an interactive HTML frontend to test the APIs below.
- **POST `/train`**: Trains the Logistic Regression model using the Titanic dataset and saves it to disk. 
- **POST `/predict`**: Accepts a JSON payload of features and returns a survival prediction using the Logistic Regression model.
- **POST `/train/nn`**: Trains a Keras Sequential Neural Network model and saves it to disk.
- **POST `/predict/nn`**: Accepts a JSON payload and returns a survival prediction using the Neural Network model.

## Setup & Installation

1. Clone this repository to your local machine.
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Start the API server:
   ```bash
   python api.py
   ```
2. Open your browser and navigate to the frontend:
   [http://127.0.0.1:12345](http://127.0.0.1:12345)

3. **Train the models**: Click **Run Training** for both models on the web UI to download the data and build `model.pkl` and `nn_model.keras` in your local directory.

4. **Test predictions**: Send a JSON array structured like this to predict survival:
   ```json
   [
     {
       "Age": 85,
       "Sex": "male",
       "Embarked": "S"
     },
     {
       "Age": 24,
       "Sex": "female",
       "Embarked": "C"
     }
   ]
   ```

## Files in this Repository

- `api.py`: The Flask server routing logic and frontend delivery.
- `model.py`: Where all core machine learning code resides (data cleaning, pandas preprocessing, training functions, and loading saved models).
- `templates/index.html`: The minimal interactive UI.
- `requirements.txt`: Python package requirements.
