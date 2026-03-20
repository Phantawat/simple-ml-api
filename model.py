import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

try:
	from tensorflow.keras.layers import Dense
	from tensorflow.keras.models import Sequential, load_model
	KERAS_AVAILABLE = True
except Exception:
	KERAS_AVAILABLE = False


DATA_URL = "http://s3.amazonaws.com/assets.datacamp.com/course/Kaggle/train.csv"
INCLUDE_COLUMNS = ['Age', 'Sex', 'Embarked', 'Survived']
TARGET_COLUMN = 'Survived'

LR_MODEL_PATH = 'model.pkl'
LR_COLUMNS_PATH = 'model_columns.pkl'
NN_MODEL_PATH = 'nn_model.keras'
NN_COLUMNS_PATH = 'nn_model_columns.pkl'


lr = None
model_columns = []
nn_model = None
nn_model_columns = []


def _to_frame(payload):
	if isinstance(payload, list):
		return pd.DataFrame(payload)
	if isinstance(payload, dict):
		return pd.DataFrame([payload])
	raise ValueError("JSON body must be an object or an array of objects")


def _build_dataset(df):
	df_ = df[INCLUDE_COLUMNS].copy()
	feature_cols = [c for c in df_.columns if c != TARGET_COLUMN]

	numeric_cols = df_[feature_cols].select_dtypes(include=[np.number]).columns
	categorical_cols = df_[feature_cols].select_dtypes(include=['object', 'string', 'category']).columns

	df_.loc[:, numeric_cols] = df_[numeric_cols].fillna(0)
	df_.loc[:, categorical_cols] = df_[categorical_cols].fillna('missing')

	df_ohe = pd.get_dummies(df_, columns=list(categorical_cols), dtype=int)
	x = df_ohe[df_ohe.columns.difference([TARGET_COLUMN])]
	y = df_ohe[TARGET_COLUMN]
	return x, y


def _build_inference_matrix(payload, columns):
	query_df = _to_frame(payload).copy()

	numeric_cols = query_df.select_dtypes(include=[np.number]).columns
	categorical_cols = query_df.select_dtypes(include=['object', 'string', 'category']).columns

	query_df.loc[:, numeric_cols] = query_df[numeric_cols].fillna(0)
	query_df.loc[:, categorical_cols] = query_df[categorical_cols].fillna('missing')

	query = pd.get_dummies(query_df, dtype=int)
	query = query.reindex(columns=columns, fill_value=0)
	return query


def train_logistic_regression():
	global lr, model_columns

	df = pd.read_csv(DATA_URL)
	x, y = _build_dataset(df)

	lr = LogisticRegression(max_iter=1000)
	lr.fit(x, y)

	model_columns = list(x.columns)
	joblib.dump(lr, LR_MODEL_PATH)
	joblib.dump(model_columns, LR_COLUMNS_PATH)

	return {'rows': int(x.shape[0]), 'features': int(x.shape[1])}


def predict_logistic_regression(payload):
	if lr is None or not model_columns:
		raise RuntimeError('Train or load the Logistic Regression model first.')

	query = _build_inference_matrix(payload, model_columns)
	prediction = lr.predict(query).astype(int).tolist()
	probabilities = lr.predict_proba(query)[:, 1].tolist()
	return {'prediction': prediction, 'probability': probabilities}


def train_neural_network(epochs=30, batch_size=32):
	global nn_model, nn_model_columns

	if not KERAS_AVAILABLE:
		raise RuntimeError('Keras/TensorFlow is not installed. Add tensorflow to requirements and install dependencies.')

	df = pd.read_csv(DATA_URL)
	x, y = _build_dataset(df)
	x_np = x.to_numpy(dtype=np.float32)
	y_np = y.to_numpy(dtype=np.float32)

	nn_model = Sequential([
		Dense(32, activation='relu', input_shape=(x_np.shape[1],)),
		Dense(16, activation='relu'),
		Dense(1, activation='sigmoid')
	])
	nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
	history = nn_model.fit(x_np, y_np, epochs=epochs, batch_size=batch_size, verbose=0)

	nn_model_columns = list(x.columns)
	nn_model.save(NN_MODEL_PATH)
	joblib.dump(nn_model_columns, NN_COLUMNS_PATH)

	accuracy = float(history.history['accuracy'][-1])
	return {'rows': int(x.shape[0]), 'features': int(x.shape[1]), 'training_accuracy': round(accuracy, 4)}


def predict_neural_network(payload):
	if nn_model is None or not nn_model_columns:
		raise RuntimeError('Train or load the neural network model first.')

	query = _build_inference_matrix(payload, nn_model_columns)
	probs = nn_model.predict(query.to_numpy(dtype=np.float32), verbose=0).ravel()
	prediction = (probs >= 0.5).astype(int).tolist()
	return {'prediction': prediction, 'probability': probs.tolist()}


def load_artifacts():
	global lr, model_columns, nn_model, nn_model_columns

	if os.path.exists(LR_MODEL_PATH) and os.path.exists(LR_COLUMNS_PATH):
		lr = joblib.load(LR_MODEL_PATH)
		model_columns = joblib.load(LR_COLUMNS_PATH)

	if KERAS_AVAILABLE and os.path.exists(NN_MODEL_PATH) and os.path.exists(NN_COLUMNS_PATH):
		nn_model = load_model(NN_MODEL_PATH)
		nn_model_columns = joblib.load(NN_COLUMNS_PATH)


if __name__ == '__main__':
	lr_metrics = train_logistic_regression()
	print(f"LR trained: rows={lr_metrics['rows']} features={lr_metrics['features']}")

	if KERAS_AVAILABLE:
		nn_metrics = train_neural_network()
		print(
			f"NN trained: rows={nn_metrics['rows']} features={nn_metrics['features']} "
			f"acc={nn_metrics['training_accuracy']}"
		)
	else:
		print('TensorFlow/Keras not installed; skipped neural network training.')