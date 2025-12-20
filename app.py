from flask import Flask, render_template, request, jsonify
from chat_analyser import analyze_chat
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        messages = data.get('messages', [])
        
        if isinstance(messages, str):
            # If single string, split by newlines
            messages = [msg.strip() for msg in messages.split('\n') if msg.strip()]
        
        if not messages:
            return jsonify({
                'error': 'No messages provided'
            }), 400
        
        result = analyze_chat(messages)
        return jsonify(result)
    
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)