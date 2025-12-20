"""
Test script for the Mental Health Chat Analyzer
"""
from chat_analyser import analyze_chat
import json

def test_example():
    """Test with the provided example"""
    test_input = {
        "messages": [
            "I feel overwhelmed every day.",
            "Nothing seems to be going right lately.",
            "I can't sleep well anymore."
        ]
    }
    
    print("="*60)
    print("Testing Mental Health Chat Analyzer")
    print("="*60)
    print("\nInput messages:")
    for i, msg in enumerate(test_input["messages"], 1):
        print(f"  {i}. {msg}")
    
    print("\nAnalyzing...")
    result = analyze_chat(test_input["messages"])
    
    print("\n" + "="*60)
    print("Results:")
    print("="*60)
    print(json.dumps(result, indent=2))
    
    # Validate output format
    required_keys = [
        "emotion", "risk_score", "risk_level", "trigger_sentences",
        "detected_patterns", "support_message", "suggestions", "disclaimer"
    ]
    
    print("\n" + "="*60)
    print("Validation:")
    print("="*60)
    all_present = True
    for key in required_keys:
        if key in result:
            print(f"✓ {key}: Present")
        else:
            print(f"✗ {key}: Missing")
            all_present = False
    
    if all_present:
        print("\n✓ All required fields are present!")
    else:
        print("\n✗ Some required fields are missing!")

if __name__ == "__main__":
    test_example()