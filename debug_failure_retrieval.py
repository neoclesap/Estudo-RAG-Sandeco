
import sys
import os

sys.path.append(os.getcwd())

from retriever import Retriever

def debug_retrieval_only():
    print("🕵️‍♂️ Debug Retrieval Puro (Sem API Key)...\n")
    
    query = "Quais as principais aplicações de dados sintéticos?"
    dataset_name = "synthetic_dataset"
    
    print(f"Query: '{query}'")
    print(f"Dataset Alvo: '{dataset_name}'")
    
    try:
        retriever = Retriever(collection_name=dataset_name)
        chunks = retriever.search(query, n_results=5)
        
        with open("chunks_found.txt", "w", encoding="utf-8") as f:
            f.write(f"Query: {query}\n")
            f.write(f"Chunks Encontrados: {len(chunks)}\n\n")
            for i, chunk in enumerate(chunks):
                f.write(f"--- [Chunk {i+1}] ---\n")
                f.write(f"{chunk}\n\n")
        print("✅ Resultado salvo em chunks_found.txt")
            
    except Exception as e:
        print(f"❌ Erro no Retriever: {e}")

if __name__ == "__main__":
    debug_retrieval_only()
