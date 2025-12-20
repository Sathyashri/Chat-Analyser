import re
import numpy as np
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the sentence transformer model (runs locally, no API needed)
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# Preprocessing functions
# -----------------------------
def preprocess_chat(text):
    """Clean and normalize text for analysis"""
    text = text.lower().strip()
    return text

# -----------------------------
# Sentence extraction
# -----------------------------
def extract_sentences(messages):
    """Extract individual sentences from messages"""
    all_sentences = []
    for msg in messages:
        # Split by sentence delimiters
        sentences = re.split(r'[.!?]+', msg)
        sentences = [s.strip() for s in sentences if s.strip()]
        all_sentences.extend(sentences)
    return all_sentences

# -----------------------------
# Get embeddings using local model
# -----------------------------
def get_embeddings(text_list):
    """Generate embeddings using local sentence transformer model"""
    if not text_list:
        return np.array([])
    embeddings = model.encode(text_list, convert_to_numpy=True, show_progress_bar=False)
    return embeddings

# -----------------------------
# Emotional patterns and mental health indicators
# -----------------------------
EMOTION_PATTERNS = {
    "chronic stress": [
        "I feel overwhelmed every day",
        "I'm constantly stressed",
        "too much pressure on me",
        "I can't handle this anymore",
        "everything is too much",
        "I feel pressured constantly",
        "I'm stressed all the time",
        "I feel overburdened"
    ],
    "stress": [
        "I feel overwhelmed",
        "too much pressure",
        "I can't relax",
        "I'm stressed out",
        "I feel pressured",
        "everything is too much"
    ],
    "burnout": [
        "I feel completely exhausted",
        "I have no energy left",
        "I am mentally drained",
        "I'm completely burnt out",
        "I can't keep going",
        "I feel emotionally drained",
        "I have nothing left to give"
    ],
    "anxiety": [
        "I feel anxious",
        "I worry constantly",
        "I feel nervous",
        "I'm worried about everything",
        "I can't stop worrying",
        "my mind is racing",
        "I feel on edge",
        "I'm always worried"
    ],
    "low motivation": [
        "I don't feel motivated",
        "nothing excites me",
        "I feel stuck",
        "I have no motivation",
        "I can't get myself to do anything",
        "I lack motivation",
        "nothing matters anymore"
    ],
    "sleep disruption": [
        "I can't sleep well",
        "I have trouble sleeping",
        "poor sleep quality",
        "insomnia",
        "I haven't been sleeping",
        "I'm having trouble sleeping",
        "I can't fall asleep",
        "I wake up constantly"
    ],
    "depression": [
        "I feel sad all the time",
        "I feel hopeless",
        "I don't care about anything",
        "I feel empty",
        "nothing matters",
        "I feel worthless",
        "I feel down constantly"
    ]
}

# -----------------------------
# Cosine similarity calculation
# -----------------------------
def cosine_similarity_score(a, b):
    """Calculate cosine similarity between two vectors"""
    if len(a.shape) == 1:
        a = a.reshape(1, -1)
    if len(b.shape) == 1:
        b = b.reshape(1, -1)
    return cosine_similarity(a, b)[0][0]

# -----------------------------
# Detect risk patterns using semantic similarity
# -----------------------------
def detect_risks(user_sentences):
    """Detect emotional patterns and risk indicators in user sentences"""
    if not user_sentences:
        return [], []
    
    user_embeddings = get_embeddings(user_sentences)
    detected_patterns = []
    trigger_sentences = []
    pattern_scores = {}

    # Check each emotional pattern
    for pattern_name, pattern_phrases in EMOTION_PATTERNS.items():
        pattern_embeddings = get_embeddings(pattern_phrases)
        
        # Calculate similarity for each user sentence against pattern phrases
        max_similarities = []
        best_matches = []
        
        for i, user_emb in enumerate(user_embeddings):
            similarities = []
            for pattern_emb in pattern_embeddings:
                sim = cosine_similarity_score(user_emb, pattern_emb)
                similarities.append(sim)
            
            max_sim = max(similarities) if similarities else 0
            max_similarities.append(max_sim)
            if max_sim > 0.6:  # Threshold for detection
                best_matches.append((i, max_sim))
        
        # If we have good matches, record the pattern
        if best_matches:
            avg_similarity = sum(score for _, score in best_matches) / len(best_matches)
            pattern_scores[pattern_name] = {
                'similarity': avg_similarity,
                'matches': best_matches,
                'triggers': [user_sentences[idx] for idx, _ in best_matches]
            }
    
    # Sort patterns by similarity score and select top matches
    sorted_patterns = sorted(pattern_scores.items(), key=lambda x: x[1]['similarity'], reverse=True)
    
    for pattern_name, pattern_data in sorted_patterns[:5]:  # Top 5 patterns
        if pattern_data['similarity'] > 0.6:
            detected_patterns.append(pattern_name)
            trigger_sentences.extend(pattern_data['triggers'][:2])  # Top 2 triggers per pattern
    
    # Remove duplicates while preserving order
    seen_patterns = set()
    unique_patterns = []
    for p in detected_patterns:
        if p not in seen_patterns:
            seen_patterns.add(p)
            unique_patterns.append(p)
    
    seen_triggers = set()
    unique_triggers = []
    for t in trigger_sentences:
        if t not in seen_triggers:
            seen_triggers.add(t)
            unique_triggers.append(t)
    
    return unique_patterns, unique_triggers[:5]

# -----------------------------
# Calculate risk score and level
# -----------------------------
def calculate_risk(detected_patterns):
    """Calculate risk score based on detected patterns"""
    if not detected_patterns:
        return 0.0, "Low"
    
    # Base score from number of patterns
    base_score = min(len(detected_patterns) * 0.15, 0.75)
    
    # Increase score for high-concern patterns
    high_concern_patterns = ["chronic stress", "depression", "burnout"]
    concern_patterns = ["anxiety", "sleep disruption"]
    
    high_concern_count = sum(1 for p in detected_patterns if any(hcp in p for hcp in high_concern_patterns))
    concern_count = sum(1 for p in detected_patterns if any(cp in p for cp in concern_patterns))
    
    if high_concern_count > 0:
        base_score = min(base_score + (high_concern_count * 0.15), 0.9)
    
    if concern_count > 0:
        base_score = min(base_score + (concern_count * 0.1), 0.85)
    
    # Determine risk level
    if base_score < 0.4:
        level = "Low"
    elif base_score < 0.7:
        level = "Moderate"
    else:
        level = "High"
    
    return round(base_score, 2), level

# -----------------------------
# Determine primary emotion
# -----------------------------
def determine_emotion(detected_patterns):
    """Determine the primary emotion based on detected patterns"""
    if not detected_patterns:
        return "Stable"
    
    # Priority order for emotions
    emotion_priority = {
        "chronic stress": "High Stress",
        "stress": "Stress",
        "burnout": "Burnout",
        "depression": "Depression",
        "anxiety": "Anxiety",
        "sleep disruption": "Sleep Issues",
        "low motivation": "Low Motivation"
    }
    
    for pattern in detected_patterns:
        if pattern in emotion_priority:
            return emotion_priority[pattern]
    
    # Default to first pattern with title case
    return detected_patterns[0].replace("_", " ").title()

# -----------------------------
# Generate support message
# -----------------------------
def generate_support_message(risk_level, detected_patterns):
    """Generate a supportive response based on risk level and patterns"""
    if risk_level == "High":
        return "It's okay to feel this way. Your feelings are valid, and it's important to prioritize your well-being. Please consider reaching out to a trusted friend, family member, or mental health professional. You don't have to face this alone."
    elif risk_level == "Moderate":
        return "It's okay to take breaks. Your feelings are valid. Remember that difficult periods are temporary, and it's important to be kind to yourself during challenging times."
    else:
        return "It's okay to feel this way. Your feelings are valid. Remember that difficult periods are temporary, and taking care of yourself is important."

# -----------------------------
# Generate suggestions
# -----------------------------
def generate_suggestions(detected_patterns, risk_level):
    """Generate personalized lifestyle improvement suggestions"""
    suggestions = []
    
    # Base suggestions
    if "chronic stress" in detected_patterns or "stress" in detected_patterns:
        suggestions.extend([
            "Practice journaling to process emotions",
            "Schedule short rest periods throughout the day",
            "Try deep breathing exercises or meditation",
            "Set boundaries to protect your time and energy"
        ])
    
    if "burnout" in detected_patterns:
        suggestions.extend([
            "Take time to rest and recover",
            "Consider discussing workload with your supervisor",
            "Engage in activities that bring you joy",
            "Practice saying no to protect your energy"
        ])
    
    if "anxiety" in detected_patterns:
        suggestions.extend([
            "Practice mindfulness or meditation techniques",
            "Try progressive muscle relaxation",
            "Limit caffeine intake",
            "Consider talking to a therapist about anxiety management"
        ])
    
    if "sleep disruption" in detected_patterns:
        suggestions.extend([
            "Establish a regular sleep schedule",
            "Create a relaxing bedtime routine",
            "Avoid screens at least one hour before bed",
            "Limit caffeine and alcohol before sleep"
        ])
    
    if "low motivation" in detected_patterns:
        suggestions.extend([
            "Break tasks into smaller, manageable steps",
            "Set small, achievable goals",
            "Engage in activities you used to enjoy",
            "Consider talking to someone about how you're feeling"
        ])
    
    if "depression" in detected_patterns:
        suggestions.extend([
            "Consider speaking with a mental health professional",
            "Try to maintain a regular routine",
            "Connect with supportive friends or family",
            "Engage in gentle physical activity if possible"
        ])
    
    # Default suggestions if no specific patterns
    if not suggestions:
        suggestions.extend([
            "Practice journaling to process emotions",
            "Schedule short rest periods throughout the day",
            "Consider speaking with a trusted friend or counselor",
            "Engage in activities that bring you joy"
        ])
    
    # Add risk-level specific suggestions
    if risk_level == "High":
        suggestions.insert(0, "Consider speaking with a mental health professional or counselor")
        suggestions.insert(1, "Reach out to someone you trust about how you're feeling")
    
    return suggestions[:5]  # Return top 5 suggestions

# -----------------------------
# Main analyzer function
# -----------------------------
def analyze_chat(messages):
    """Main function to analyze chat messages and return results"""
    if not messages:
        return {
            "emotion": "No content",
            "risk_score": 0.0,
            "risk_level": "Low",
            "trigger_sentences": [],
            "detected_patterns": [],
            "support_message": "Please provide some chat content to analyze.",
            "suggestions": [],
            "disclaimer": "This is not medical advice. Please consult a healthcare professional for personalized support."
        }
    
    # Extract sentences
    sentences = extract_sentences(messages)
    
    # Detect risks and patterns
    detected_patterns, trigger_sentences = detect_risks(sentences)
    
    # Calculate risk score and level
    risk_score, risk_level = calculate_risk(detected_patterns)
    
    # Determine primary emotion
    emotion = determine_emotion(detected_patterns)
    
    # Generate support message
    support_message = generate_support_message(risk_level, detected_patterns)
    
    # Generate suggestions
    suggestions = generate_suggestions(detected_patterns, risk_level)
    
    # Build result
    result = {
        "emotion": emotion,
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "trigger_sentences": trigger_sentences,
        "detected_patterns": detected_patterns,
        "support_message": support_message,
        "suggestions": suggestions,
        "disclaimer": "This is not medical advice. Please consult a healthcare professional for personalized support."
    }
    
    return result

# -----------------------------
# Test the analyzer
# -----------------------------
if __name__ == "__main__":
    # Test with example input
    test_input = {
        "messages": [
            "I feel overwhelmed every day.",
            "I get suicidal thoughts at nights",
            "I think I should visit a rehab centre"
        ]
    }
    
    print("Analyzing chat messages...")
    result = analyze_chat(test_input["messages"])
    
    import json
    print("\n" + "="*50)
    print("Analysis Result:")
    print("="*50)
    print(json.dumps(result, indent=2))