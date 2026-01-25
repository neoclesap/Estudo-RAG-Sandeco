# Nome do Arquivo: generation.py
"""
OBJETIVO:
Responsável pela geração de texto (Generation). É a "boca" do sistema.
Ele recebe o prompt pronto e envia para a Inteligência Artificial (Gemini)
para que ela escreva a resposta final.
"""

import google.generativeai as genai
import config # <--- Usando nossas configurações

class Generation:
    def __init__(self):
        # Configura a chave da API pegando do arquivo config.py
        # Isso remove a necessidade de carregar .env aqui dentro
        if not config.GEMINI_API_KEY:
            print("⚠️ AVISO: GEMINI_API_KEY não encontrada no config!")
            
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model_name = config.MODEL_NAME

    def generate(self, prompt):
        """Envia o prompt para o Google Gemini e retorna o texto"""
        try:
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"❌ Erro na geração da resposta: {e}"