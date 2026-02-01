
import sys
import os
import google.generativeai as genai
import config
import prompts
from dotenv import load_dotenv

load_dotenv(override=True) # Força recarga do .env local

sys.path.append(os.getcwd())

def debug_generation():
    print("🧪 Testando Geração com os Chunks encontrados...\n")
    
    # 1. Carregar os chunks salvos (simulando o Retrieval)
    try:
        with open("chunks_found.txt", "r", encoding="utf-8") as f:
            content = f.read()
    except:
        print("❌ Arquivo chunks_found.txt não encontrado. Rode o debug_failure_retrieval.py primeiro.")
        return

    # Extrair os textos dos chunks (limpeza básica do log)
    # Na verdade, vou colar hardcoded um pedaço representativo do chunk 1 e 3 para ser mais fiel ao teste controlado
    
    chunks_mock = """
    Chunk 1: ...synthetic aerial datasets for UAV detection... unlike real data... synthetic data enables balanced datasets...
    Chunk 2: ...wire detection and drone navigation... close encounters with objects...
    """
    
    print("Contexto Mockado (baseado nos chunks reais):")
    print(chunks_mock)
    
    # 2. Montar o Prompt RAG Atual
    prompt = prompts.RAG_TEMPLATE.format(
        context=chunks_mock,
        history="",
        question="Quais as principais aplicações de dados sintéticos?"
    )
    
    print("\nPrompt Enviado ao Modelo:\n", prompt)
    
    # 3. Gerar Resposta (Usando Gemini diretamente para evitar erro de app)
    # (Preciso da chave aqui. Se der erro de chave de novo, vou assumir falha de prompt mas é arriscado)
    # Vou importar config e tentar usar
    
    if not config.GEMINI_API_KEY:
         print("❌ Sem chave no config.")
         return
         
    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash") # Usando um modelo rápido padrão
    
    try:
        response = model.generate_content(prompt)
        print("\n🤖 RESPOSTA DO MODELO:\n")
        print(response.text)
    except Exception as e:
        print(f"❌ Erro na API Gemini: {e}")

if __name__ == "__main__":
    import config # Garantir load
    debug_generation()
