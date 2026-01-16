import os
from dotenv import load_dotenv

# Tenta carregar
load_dotenv()

chave = os.getenv("OPENAI_API_KEY")

print("-" * 30)
print(f"📂 Diretório atual: {os.getcwd()}")
print(f"🔍 Procurando .env aqui...")

if os.path.exists(".env"):
    print("✅ Arquivo .env ENCONTRADO!")
else:
    print("❌ Arquivo .env NÃO encontrado nesta pasta.")

print("-" * 30)
if chave:
    print(f"✅ Chave carregada com sucesso: {chave[:5]}...{chave[-3:]}")
else:
    print("❌ ERRO: A variável OPENAI_API_KEY não foi lida (está vazia ou com nome errado).")
print("-" * 30)