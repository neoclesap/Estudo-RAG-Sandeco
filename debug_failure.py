
import sys
import os

# Adiciona o diretório atual ao path
sys.path.append(os.getcwd())

from agentRAG.agentRAGemini import AgentRAGemini
from retriever import Retriever
import config

def debug_failure():
    print("🕵️‍♂️ Diagnosticando Falha: 'Principais aplicações de dados sintéticos'...\n")
    
    query = "Quais as principais aplicações de dados sintéticos?"
    
    # 1. Testar Router
    print(">>> 1. Verificando Roteador (Router)...")
    try:
        agent = AgentRAGemini()
        decision = agent.query(query, []) # Sem histórico
        print(f"   Decisão do Router: {decision}")
        
        dataset_chosen = decision.get('dataset_name')
        query_rewritten = decision.get('query')
        
    except Exception as e:
        print(f"❌ Erro no Router: {e}")
        return

    if not dataset_chosen or dataset_chosen == "general_knowledge":
        print(f"⚠️ AVISO: O Router escolheu '{dataset_chosen}'. Isso pode explicar o erro se a informação estiver nos PDFs.")
        # Se escolheu general, o teste de retrieval abaixo pode falhar se não forçarmos, 
        # mas vamos tentar buscar no 'synthetic_dataset' forçado para ver se os chunks existem.
        dataset_to_search = "synthetic_dataset"
        print(f"   -> Forçando busca em '{dataset_to_search}' para verificar se os dados existem lá...")
    else:
        dataset_to_search = dataset_chosen

    # 2. Testar Retriever
    print(f"\n>>> 2. Verificando Retriever na base '{dataset_to_search}'...")
    try:
        retriever = Retriever(collection_name=dataset_to_search)
        chunks = retriever.search(query_rewritten if query_rewritten else query, n_results=5)
        
        print(f"   Chunks Encontrados: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"   --- Chunk {i+1} ---")
            print(f"   {chunk[:150]}...") # Mostra o início do chunk
            
        if len(chunks) == 0:
             print("❌ ERRO CRÍTICO: Nenhum chunk encontrado. O banco pode estar vazio ou a busca falhou.")
             
    except Exception as e:
        print(f"❌ Erro no Retriever: {e}")

if __name__ == "__main__":
    debug_failure()
