
import sys
import os

# Adiciona o diretório atual ao path para importar os módulos
sys.path.append(os.getcwd())

from agentRAG.agentRAGemini import AgentRAGemini

def test_router():
    print("🚀 Iniciando Teste do Router (AgentRAGemini)...\n")
    
    agent = AgentRAGemini()
    import config
    print(f"DEBUG: Key Loaded: {config.GEMINI_API_KEY[:5]}...{config.GEMINI_API_KEY[-3:] if config.GEMINI_API_KEY else 'None'}")
    
    # --- CENÁRIO 1: Memória / Referência ---
    print("--- Cenário 1: Teste de Referência (Memória) ---")
    history_mock = [
        {"role": "user", "content": "Quais são as aplicações de dados sintéticos?"},
        {"role": "assistant", "content": "1. Treinamento de IA\n2. Privacidade de Dados\n3. Simulação de Cenários"}
    ]
    query_ref = "Me fale mais sobre a segunda."
    
    print(f"Histórico: {[msg['content'] for msg in history_mock]}")
    print(f"Pergunta: '{query_ref}'")
    
    decision_ref = agent.query(query_ref, history_mock)
    print(f"Resultado JSON: {decision_ref}")
    
    query_result = decision_ref.get('query', '').lower()
    if "privacidade" in query_result or "dados" in query_result:
        print("✅ SUCESSO: A query foi reescrita corretamente com o contexto do item 2.")
    else:
        print(f"❌ FALHA: A query não parece ter capturado o contexto. Resultado: {query_result}")

    print("\n")

    # --- CENÁRIO 2: Conhecimento Geral ---
    print("--- Cenário 2: Teste de Conhecimento Geral ---")
    query_gen = "O que é a Constituição Federal?"
    history_empty = []
    
    print(f"Pergunta: '{query_gen}'")
    decision_gen = agent.query(query_gen, history_empty)
    print(f"Resultado JSON: {decision_gen}")
    
    dataset_result = decision_gen.get('dataset_name', '')
    if dataset_result == "general_knowledge":
        print("✅ SUCESSO: O roteador escolheu 'general_knowledge'.")
    else:
        print(f"❌ FALHA: O roteador escolheu a base errada: {dataset_result}")

if __name__ == "__main__":
    test_router()
