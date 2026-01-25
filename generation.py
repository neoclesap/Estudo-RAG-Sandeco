import os
from dotenv import load_dotenv

# 🔄 PONTO DE TROCA DE LLM (IMPORT):
# Para Gemini use: from google import genai
from openai import OpenAI 

load_dotenv()

class Generation:
    
    def __init__(self):
        # 🔄 PONTO DE TROCA DE LLM (CONFIGURAÇÃO):
        # Para Gemini use:
        # self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        # self.model = "gemini-1.5-flash"
        
        # Configuração Atual (OpenAI):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = "gpt-4o-mini"
      
    def generate(self, prompt):
        try:
            # 🔄 PONTO DE TROCA DE LLM (EXECUÇÃO):
            # Para Gemini use:
            # response = self.client.models.generate_content(model=self.model, contents=prompt)
            # return response.text

            # Execução Atual (OpenAI):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Erro na geração: {e}"