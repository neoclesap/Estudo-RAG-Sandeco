from google import genai
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Erro: Chave GEMINI_API_KEY não encontrada no .env")
else:
    print(f"🔑 Usando chave final: ...{api_key[-4:]}")
    print("🔍 Listando modelos disponíveis na sua conta...")
    
    try:
        client = genai.Client(api_key=api_key)
        
        # Lista simples de todos os modelos
        for m in client.models.list():
            # Imprime apenas o nome, que é o que precisamos
            print(f" 📦 {m.name}")
            
    except Exception as e:
        print(f"❌ Erro ao listar: {e}")