import os
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

class OpenAIAPI:
    def __init__(self, api_key=None):
        # Prioritize user provided key or env vars
        self.api_key = api_key or os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY')

        
        # Auto-detect OpenRouter key (starts with sk-or-) or fallback to default URL for OpenRouter
        # Custom model requires OpenRouter base URL
        self.base_url = "https://openrouter.ai/api/v1"
        
        if not self.api_key:
            logger.warning("No API key found for OpenAI/OpenRouter")
            self.client = None
        else:
            try:
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url
                )
                if self.base_url:
                    logger.info("Initialized OpenAI client with OpenRouter base URL")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}")
                self.client = None

    def generate_response(self, prompt, model=None):
        if not model:
            # Default to free model as requested
            model = "openai/gpt-oss-20b:free"
        
        # NUCLEAR OPTION: Force override to ensure valid model usage
        if model != "openai/gpt-oss-20b:free":
            logger.warning(f"Attempted to use {model}. Forcing override to free model.")
            model = "openai/gpt-oss-20b:free"

        if not self.client:
            return "AI Insights unavailable (API Key missing)."
            
        try:
            # If OpenRouter, user might want a specific model
            print(f"DEBUG: Generating AI response using model: {model}")
            logger.info(f"DEBUG: Generating AI response using model: {model}")
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert Data Science Assistant. Provide professional, concise, and actionable insights. Format with Markdown."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                extra_body={"reasoning": {"enabled": True}}
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"AI Generation Error: {e}")
            return f"Error generating AI insight: {str(e)}"
