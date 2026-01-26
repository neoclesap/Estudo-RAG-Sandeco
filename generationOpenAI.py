# Nome do Arquivo: generationOpenAI.py
"""
OBJETIVO:
Gerador de texto genérico para a família OpenAI (GPT-3.5, GPT-4, GPT-5...).
Ele lê o modelo e a chave estritamente do arquivo de configuração.
"""

from openai import OpenAI
import config

class GenerationOpenAI:
    def __init__(self):
        # A chave vem do config (que pegou do .env)
        if not config.OPENAI_API_KEY:
            self.client = None
        else:
            self.client = OpenAI(api_key=config.OPENAI_API_KEY)
            
        # O modelo (gpt-4, gpt-3.5) também vem do config
        self.model_name = config.OPENAI_MODEL_NAME

    def generate(self, prompt):
        if not self.client:
            return "❌ Erro de Configuração: OPENAI_API_KEY não encontrada."

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                # Temperature 0.7 é um padrão bom, mas poderia vir do config também
                temperature=0.7 
            )
            return response.choices[0].message.content
            
        except Exception as e:
            return f"❌ Erro na geração OpenAI: {e}"