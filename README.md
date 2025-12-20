# AI Mental Health Chat Analyzer (Well-Being Risk Detector)

An AI-powered system that analyzes user chat messages to detect emotional patterns and risk signals using semantic intent recognition. **Runs entirely offline with no API costs!**

## Features

- 🔍 **Semantic Pattern Detection**: Uses local embeddings to detect emotional patterns
- 📊 **Risk Assessment**: Generates risk scores and levels
- 💡 **Supportive Responses**: Provides empathetic support messages
- 🌱 **Lifestyle Suggestions**: Offers personalized improvement suggestions
- 🆓 **No API Costs**: Uses local sentence-transformers model (runs offline)
- 🌐 **Web Interface**: Beautiful, user-friendly web UI

## Detected Patterns

The system can detect:
- Chronic Stress
- Burnout
- Anxiety indicators
- Low motivation
- Sleep disruption
- Depression signals

## Installation

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Note: The first run will download the sentence-transformer model (~80MB) automatically. This only happens once.

2. **Run the application**:
   ```bash
   python app.py
   ```

3. **Open your browser** and navigate to:
   ```
   http://localhost:5000
   ```

## Usage

### Web Interface

1. Open the web interface at `http://localhost:5000`
2. Enter chat messages (one per line)
3. Click "Analyze Chat"
4. View the results with risk score, detected patterns, and suggestions

### Programmatic Usage

```python
from chat_analyser import analyze_chat

messages = [
    "I feel overwhelmed every day.",
    "Nothing seems to be going right lately.",
    "I can't sleep well anymore."
]

result = analyze_chat(messages)
print(result)
```

### API Endpoint

```bash
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      "I feel overwhelmed every day.",
      "Nothing seems to be going right lately.",
      "I can't sleep well anymore."
    ]
  }'
```

## Expected Output Format

```json
{
  "emotion": "High Stress",
  "risk_score": 0.81,
  "risk_level": "Moderate",
  "trigger_sentences": [
    "I feel overwhelmed every day.",
    "I can't sleep well anymore."
  ],
  "detected_patterns": ["chronic stress", "sleep disruption"],
  "support_message": "It's okay to take breaks. Your feelings are valid. Remember that difficult periods are temporary.",
  "suggestions": [
    "Practice journaling to process emotions",
    "Schedule short rest periods throughout the day",
    "Consider speaking with a trusted friend or counselor"
  ],
  "disclaimer": "This is not medical advice. Please consult a healthcare professional for personalized support."
}
```

## Technical Details

- **Backend**: Python with Flask
- **Embedding Model**: sentence-transformers `all-MiniLM-L6-v2` (runs locally)
- **Analysis Method**: Cosine similarity between user messages and emotional pattern embeddings
- **Frontend**: HTML, CSS, JavaScript (vanilla)

## Important Disclaimers

⚠️ **This tool is not a substitute for professional medical advice, diagnosis, or treatment.**

- This analyzer provides general insights and suggestions based on text analysis
- If you're experiencing a mental health emergency, please contact:
  - Emergency services (911 in the US)
  - Crisis helplines (988 Suicide & Crisis Lifeline in the US)
  - Your local mental health services

- Always consult with qualified mental health professionals for proper assessment and treatment

## Privacy

- All processing happens locally on your machine
- No data is sent to external servers
- No API calls are made
- Your messages remain private

## Requirements

- Python 3.8+
- ~500MB disk space (for the model)
- Internet connection only needed for initial model download