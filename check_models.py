from dotenv import load_dotenv
import os
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

try:
    client = genai.Client(api_key=api_key)
    print("🔎 Listando modelos disponíveis para sua chave:")
    print("-" * 40)
    # Correção: No novo SDK, o comando é .list()
    for model in client.models.list():
        print(f"✅ {model.name}")
except Exception as e:
    print(f"❌ Erro ao listar: {e}")