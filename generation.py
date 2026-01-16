from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

class Generation:
    
    # AJUSTE 1: Mudei para o modelo "1.5-flash" que é o estável atual.
    # Se você tiver acesso ao 2.0, pode mudar para "gemini-2.0-flash-exp"
    def __init__(self, model="gemini-1.5-flash"):
        load_dotenv()
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("❌ Erro: A variável GEMINI_API_KEY não foi encontrada no arquivo .env")

        # Inicializa o cliente uma única vez
        self.client = genai.Client(api_key=api_key)
        self.model = model
     
    def generate(self, prompt):
        try:
            # AJUSTE 2: Usa o self.client (o mesmo criado no init)
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3, # Deixa a resposta mais focada (menos criativa/alucinação)
                )
            )

            return response.text
            
        except Exception as e:
            return f"❌ Erro na geração da resposta com Gemini: {str(e)}"