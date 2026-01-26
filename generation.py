# Nome do Arquivo: generation.py (RAIZ)
"""
OBJETIVO:
Gerador de texto usando Google Gemini.
NOTA: Erros de API (como chave inválida) sobem para o app.py tratar.
"""

import google.generativeai as genai
import config

class Generation:
    def __init__(self):
        # Verifica se a chave existe no config
        if not hasattr(config, 'GEMINI_API_KEY') or not config.GEMINI_API_KEY:
             raise ValueError("GEMINI_API_KEY não encontrada no config.py!")
             
        genai.configure(api_key=config.GEMINI_API_KEY)
        
        # CORREÇÃO CRÍTICA: Usa o nome correto da variável
        # Se não encontrar no config, usa um valor padrão para não quebrar
        self.model_name = getattr(config, 'GEMINI_MODEL_NAME', "gemini-2.5-flash")

    def generate(self, prompt):
        """Gera a resposta. Se falhar, o erro sobe para o app.py."""
        # Sem try/except aqui. Deixamos o erro acontecer para ativar a redundância.
        model = genai.GenerativeModel(self.model_name)
        response = model.generate_content(prompt)
        
        # Proteção contra respostas vazias (que deixariam o sistema mudo)
        if not response or not response.text:
            return "⚠️ A IA não retornou texto (Resposta vazia)."
            
        return response.text
    