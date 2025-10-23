import os
from llama_cpp import Llama
import time
import re

class SaraChatBot:
    def __init__(self, model_path="models/prodigy_sara.gguf"):
        print("🔄 Initializing Sara (Llama model)...")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        self.llm = Llama(
            model_path=model_path,
            n_ctx=1024,
            n_threads=8,
            n_batch=512,
            verbose=False,
            use_mlock=False,
            use_mmap=True
        )
        print("✅ Sara (Llama) is ready!")

    def generate(self, user_input):
        """Get Sara's concise 50-token response"""
        start_time = time.time()
        
        prompt = self._build_prompt(user_input)
        
        try:
            output = self.llm(
                prompt,
                max_tokens=50,
                temperature=0.4,
                top_p=0.9,
                stop=["\n\n", "User:", "Human:", "###"],
                echo=False,
                stream=False
            )
            
            response = output['choices'][0]['text'].strip()
            response = self._clean_response(response)
            
            return response
            
        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"

    def _build_prompt(self, user_input):
        """Build efficient prompt"""
        system_prompt = """You are Sara, a helpful AI assistant. You provide concise, summarized answers limited to 50 tokens. Be direct and to the point while maintaining helpfulness.

Important Guidelines:
- Maximum 50 tokens per response
- Be clear and concise
- Focus on key information
- Avoid unnecessary details
- Never use honorifics like 'ma'am', 'sir', 'madam', 'mr.', 'ms.' etc.
- Speak directly without formal titles
- Use bullet points when helpful
- Keep responses focused and professional"""

        return f"""{system_prompt}

User: {user_input}
Sara:"""

    def _clean_response(self, response):
        """Clean and format the response - remove honorifics and formalities"""
        honorifics = [
            r'\bma\'am\b', r'\bsir\b', r'\bmadam\b', r'\bmr\.\b', r'\bms\.\b',
            r'\bmrs\.\b', r'\bmiss\b', r'\bof course\s*,\s*', r'\bcertainly\s*,\s*',
            r'\bI understand\s*,\s*', r'\bI see\s*,\s*'
        ]
        
        for honorific in honorifics:
            response = re.sub(honorific, '', response, flags=re.IGNORECASE)
        
        response = re.sub(r'^Sara:\s*', '', response)
        response = re.sub(r'\s+', ' ', response)
        response = re.sub(r'\s*,\s*,', ',', response)
        response = re.sub(r'\s*\.\s*\.', '.', response)
        response = response.strip()
        response = re.sub(r'^[.,]\s*', '', response)
        
        if response and len(response) > 0:
            response = response[0].upper() + response[1:] if response[0].isalpha() else response
        
        if response and response[-1] not in ['.', '!', '?']:
            response += '.'
            
        return response