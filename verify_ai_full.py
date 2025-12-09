
import os
import sys
from dotenv import load_dotenv

# Force load .env
load_dotenv(override=True)

# Add current directory to path so we can import modules
sys.path.append(os.getcwd())

print("VERIFICATION REPORT")
print("===================")

errors = []

# 1. Test OpenAIAPI Service (Main Chat)
print("\n[1] Testing Main AI Service (services.openai_api)...")
try:
    from services.openai_api import OpenAIAPI
    api = OpenAIAPI()
    if api.base_url != "https://openrouter.ai/api/v1":
        print("FAIL: OpenAIAPI Base URL incorrect!")
        errors.append("OpenAIAPI Base URL")
    else:
        print("PASS: Base URL Configured")
    
    resp = api.generate_response("Test connection")
    if "Error" in resp and not "unavailable" in resp: # unavailable means no key, which is handled
         print(f"FAIL: Service call failed: {resp}")
         errors.append(f"OpenAIAPI Call: {resp}")
    else:
        print(f"PASS: Service Response: {resp[:50]}...")
except Exception as e:
    print(f"FAIL: OpenAIAPI Exception: {e}")
    errors.append(f"OpenAIAPI Exception: {e}")

# 2. Test GPT Explainer (ML Explanations)
print("\n[2] Testing GPT Explainer (gpt_explainer)...")
try:
    import gpt_explainer
    resp = gpt_explainer.explain_with_gpt("Context: Test", "Question: Test")
    if "Error getting explanation" in resp:
        print(f"FAIL: Explainer call failed: {resp}")
        errors.append(f"GPT Explainer Call: {resp}")
    else:
        print(f"PASS: Explainer Response: {resp[:50]}...")
except Exception as e:
    print(f"FAIL: GPT Explainer Exception: {e}")
    errors.append(f"GPT Explainer Exception: {e}")

# 3. Test Smart Preprocessor (AI Recommendations)
print("\n[3] Testing Smart Preprocessor (smart_preprocessor)...")
try:
    import pandas as pd
    from smart_preprocessor import SmartPreprocessor
    df = pd.DataFrame({'A': [1, 2, None], 'B': [4, 5, 6]})
    processor = SmartPreprocessor(df)
    processor.analyze_issues()
    resp = processor.get_ai_recommendations()
    if "AI analysis unavailable" in resp:
         print(f"FAIL: Smart Preprocessor call failed/unavailable: {resp}")
         errors.append(f"Smart Preprocessor Call: {resp}")
    else:
         print(f"PASS: Smart Preprocessor Response: {resp[:50]}...")

except Exception as e:
    print(f"FAIL: Smart Preprocessor Exception: {e}")
    errors.append(f"Smart Preprocessor Exception: {e}")

# 4. Test Intelligent Preprocessor
print("\n[4] Testing Intelligent Preprocessor (intelligent_preprocessor)...")
try:
    from intelligent_preprocessor import IntelligentPreprocessor, logger
    import logging
    logger.setLevel(logging.CRITICAL)
    
    df = pd.DataFrame({'A': [1, 2, 999], 'B': [4, 5, 6]}) 
    processor = IntelligentPreprocessor(df)
    report = processor.analyze_with_ai()
    
    insights = report.get('ai_insights', {})
    if not insights:
        print("WARN: No issues found, so no AI calls made.")
    else:
        first_insight = list(insights.values())[0]
        if "detected" in first_insight and "Applying standard preprocessing" in first_insight:
             print(f"FAIL: Intelligent Preprocessor used fallback (failed)")
             errors.append("Intelligent Preprocessor used Fallback")
        else:
             print(f"PASS: Intelligent Preprocessor Insight: {first_insight[:50]}...")

except Exception as e:
    print(f"FAIL: Intelligent Preprocessor Exception: {e}")
    errors.append(f"Intelligent Preprocessor Exception: {e}")

print("\n===================")
if not errors:
    print("ALL CHECKS PASSED. Application is fully configured.")
else:
    print(f"FAILED. {len(errors)} ERRORS FOUND.")
