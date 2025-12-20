"""
Interactive Mental Health Chat Analyzer
Allows you to input your own messages for analysis
"""
from chat_analyser import analyze_chat
import json

def main():
    print("="*60)
    print("AI Mental Health Chat Analyzer - Interactive Mode")
    print("="*60)
    print("\nEnter your chat messages (one per line).")
    print("Type 'DONE' on a new line when finished, or press Ctrl+C to exit.\n")
    
    messages = []
    
    try:
        while True:
            message = input(f"Message {len(messages) + 1}: ").strip()
            
            if message.upper() == 'DONE':
                break
            
            if message:
                messages.append(message)
            else:
                print("Please enter a message or type 'DONE' to finish.")
    
    except KeyboardInterrupt:
        print("\n\nExiting...")
        if not messages:
            return
    
    if not messages:
        print("\nNo messages entered. Exiting.")
        return
    
    print("\n" + "="*60)
    print("Analyzing your messages...")
    print("="*60 + "\n")
    
    result = analyze_chat(messages)
    
    print("\n" + "="*60)
    print("Analysis Results:")
    print("="*60)
    print(json.dumps(result, indent=2))
    
    print("\n" + "="*60)
    print("Summary:")
    print("="*60)
    print(f"Emotion Detected: {result['emotion']}")
    print(f"Risk Score: {result['risk_score']} ({result['risk_level']} Risk)")
    print(f"\nDetected Patterns: {', '.join(result['detected_patterns'])}")
    print(f"\nSupport Message: {result['support_message']}")
    print(f"\nSuggestions:")
    for i, suggestion in enumerate(result['suggestions'], 1):
        print(f"  {i}. {suggestion}")
    print(f"\n{result['disclaimer']}")

if __name__ == "__main__":
    main()

