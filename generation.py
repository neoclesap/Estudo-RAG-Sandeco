from google import genai
from dotenv import load_dotenv
import os

class Generation:
    # AQUI ESTÁ A MUDANÇA: O padrão agora é o modelo que funcionou
    def __init__(self, model="gemini-flash-latest"):
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)
        self.model = model
     
    def generate(self, prompt):
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            return f"⚠️ Erro técnico na geração: {e}"