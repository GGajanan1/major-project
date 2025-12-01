import sys
import os

src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.append(src_path)

from infer import predict_news
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS


# Add the 'src' directory to the Python path



app = Flask(__name__)
CORS(app)  # Enable CORS for all routes


@app.route('/')
def home():
    """Serve the main UI page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for news prediction."""
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({
                'error': 'No text provided',
                'message': 'Please provide news text in the request body with key "text"'
            }), 400

        text = data['text'].strip()

        if not text:
            return jsonify({
                'error': 'Empty text',
                'message': 'Please provide non-empty news text'
            }), 400

        # Make prediction
        result = predict_news(text)

        return jsonify({
            'success': True,
            'result': result
        })

    except Exception as e:
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500


@app.route('/features')
def features():
    """Features page."""
    return render_template('features.html')


@app.route('/about')
def about():
    """About page."""
    return render_template('about.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'Fake News Detection API is running'
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
