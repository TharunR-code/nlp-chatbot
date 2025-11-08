from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os, json
import subprocess
from chatbot import get_response, INTENTS, load_model_if_exists

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health():
    """Simple health check used by the UI."""
    # return list of intents count as extra info
    try:
        count = len(INTENTS)
    except Exception:
        count = 0
    return jsonify({"success": True, "status": "ok", "intents_count": count})

@app.route('/api/intents', methods=['GET'])
def get_intents():
    tags = []
    for tag, obj in INTENTS.items():
        tags.append({"tag": tag, "patterns": obj.get("patterns", [])})
    return jsonify({"success": True, "intents": tags})

@app.route('/api/chat', methods=['POST'])
def chat_api():
    data = request.get_json() or {}
    message = data.get('message', '')
    if not message:
        return jsonify({'success': False, 'error': 'Please send a message.'}), 400
    out = get_response(message)
    return jsonify({'success': True, 'intent': out['intent'], 'score': out['score'], 'reply': out['reply'], 'method': out['method']})

@app.route('/api/train', methods=['POST'])
def train_api():
    """
    Retrains model by running train_intents.py and then reloads it into memory.
    """
    if not os.path.exists('intents.json'):
        return jsonify({'success': False, 'error': 'intents.json not found.'}), 400
    # run training script synchronously
    rc = os.system('python train_intents.py')
    if rc != 0:
        return jsonify({'success': False, 'error': 'Training failed. Check server logs.'}), 500
    # reload model into memory
    loaded = load_model_if_exists()
    if not loaded:
        return jsonify({'success': False, 'error': 'Model retrained but reload failed.'}), 500
    return jsonify({'success': True, 'message': 'Training completed and model reloaded.'})

@app.route('/api/reload', methods=['POST'])
def reload_api():
    loaded = load_model_if_exists()
    if not loaded:
        return jsonify({'success': False, 'error': 'Reload failed. No model files found.'}), 500
    return jsonify({'success': True, 'message': 'Model reloaded successfully.'})

if __name__ == '__main__':
    app.run(debug=True)
