# Dependencies
from flask import Flask, request, jsonify, render_template
import traceback
import sys

import model


# Your API definition
app = Flask(__name__)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/train', methods=['POST'])
def train_lr():
    try:
        metrics = model.train_logistic_regression()
        return jsonify({'status': 'ok', 'model': 'logistic_regression', **metrics})
    except Exception:
        return jsonify({'status': 'error', 'trace': traceback.format_exc()}), 500


@app.route('/predict', methods=['POST'])
def predict_lr():
    try:
        payload = request.get_json(force=True)
        result = model.predict_logistic_regression(payload)
        return jsonify({'status': 'ok', 'model': 'logistic_regression', **result})
    except RuntimeError as exc:
        return jsonify({'status': 'error', 'message': str(exc)}), 400
    except Exception:
        return jsonify({'status': 'error', 'trace': traceback.format_exc()}), 500


@app.route('/train/nn', methods=['POST'])
def train_nn():
    try:
        body = request.get_json(silent=True) or {}
        epochs = int(body.get('epochs', 30))
        batch_size = int(body.get('batch_size', 32))
        metrics = model.train_neural_network(epochs=epochs, batch_size=batch_size)
        return jsonify({'status': 'ok', 'model': 'keras_neural_network', **metrics})
    except RuntimeError as exc:
        return jsonify({'status': 'error', 'message': str(exc)}), 400
    except Exception:
        return jsonify({'status': 'error', 'trace': traceback.format_exc()}), 500


@app.route('/predict/nn', methods=['POST'])
def predict_nn():
    try:
        payload = request.get_json(force=True)
        result = model.predict_neural_network(payload)
        return jsonify({'status': 'ok', 'model': 'keras_neural_network', **result})
    except RuntimeError as exc:
        return jsonify({'status': 'error', 'message': str(exc)}), 400
    except Exception:
        return jsonify({'status': 'error', 'trace': traceback.format_exc()}), 500


if __name__ == '__main__':
    try:
        port = int(sys.argv[1]) # This is for a command-line input
    except Exception:
        port = 12345 # If you don't provide any port the port will be set to 12345

    model.load_artifacts()
    app.run(port=port, debug=True)