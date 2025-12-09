import os
import sys
# Ensure correct path for imports
sys.path.append(os.getcwd())

from openai_api import OpenAIAPI
from dotenv import load_dotenv

# Load env vars just in case, though OpenAIAPI handles it
load_dotenv()

def test_ai():
    print("Testing OpenAIAPI...")
    try:
        ai = OpenAIAPI()
        print(f"API Key configured: {ai.api_key[:5]}...")
        
        prompt = "Analyze this dataset summary: Shape (100, 5), Columns ['A', 'B'], Missing 0. Explain what this data looks like in 1 sentence."
        print(f"Sending prompt: {prompt}")
        
        response = ai.generate_response(prompt, system_prompt="You are a data science expert.", max_tokens=100)
        print("Response received:")
        print(response)
        return True
    except Exception as e:
        print(f"Error testing AI: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_ai()
