# ==============================================================================
# 📂 NOME DO ARQUIVO: hybrid_retriever.py      (Orquetra BUSCA no Mundos de Vetores e de Grafos)
# ==============================================================================
# 🎯 OBJETIVO:
#    Atuar como um "Funcionário Especialista" sob ordens do "Chefe" (main_busca).
#    Executa a recuperação de informações em duas fontes simultâneas:
#    1. Vetorial (ChromaDB): Busca por similaridade semântica (Detalhes).
#    2. Grafo (Neo4j): Busca por Resumos de Comunidades (Visão Global/Macro).
#    O resultado combinado é formatado para ser consumido posteriormente 
#    pelo módulo de 'augmentation' (Memory/Generation). 
#    
#    Ele sai correndo para buscar os ingredientes frescos baseados no pedido.
#    Vai no Supermercado (ChromaDB) pegar itens específicos (Vetores/Texto).
#    Vai na Feira de Orgânicos (Neo4j) pegar itens conectados e resumos globais (Grafo/Comunidades).
#    Sub-funcionário: graph_query/graph_queries.py (É a lista de compras específica para a feira orgânica/Grafo).
#    Obs.: funciona como um funcionário do main_busca.py, o chefe ou gerente! 
#    Ele recebe a ordem. 
#    Ele tem as chaves do estoque (Chroma e Neo4j).
#    Ele faz o trabalho pesado de ir lá, pegar, empacotar e devolver o resultado para o Chefe.
#
#    NOTA: Segue a estrutura do Cap. 6, combinando chunks locais com resumos globais.
# ==============================================================================
# 📥 INPUTS:
#    - dataset_name (str): Nome da coleção (pasta) onde buscar.
#    - query (str): A pergunta do usuário.
#
# 📤 OUTPUTS:
#    - results (dict): Dicionário contendo:
#        {
#           "vector_results": [lista de textos dos vetores],
#           "graph_results": [lista de resumos das comunidades]
#        }
# ==============================================================================

import os
import chromadb
# Importa a classe oficial do livro que acabamos de criar
from graph_query.graph_queries import GraphQuery

class HybridRetriever:
    def __init__(self, dataset_name: str = "synthetic_dataset"):
        """
        Inicializa o buscador híbrido preparando as conexões com os bancos.
        """
        self.dataset_name = dataset_name
        
        # --- 1. CONEXÃO VETORIAL (ChromaDB) ---
        try:
            # Aponta para a pasta de dados na raiz do projeto
            db_path = os.path.join(os.getcwd(), "chroma_db")
            
            self.client = chromadb.PersistentClient(path=db_path)
            
            # Tenta pegar a coleção específica (ex: 'direito_constitucional')
            self.vector_collection = self.client.get_collection(name=dataset_name)
        except Exception as e:
            print(f"⚠️ Aviso: Não foi possível carregar coleção vetorial '{dataset_name}': {e}")
            self.vector_collection = None

        # --- 2. CONEXÃO GRAFO (Neo4j - Via GraphQuery) ---
        try:
            # Instancia a classe que contém as queries prontas do livro
            self.graph_query_service = GraphQuery()
        except Exception as e:
            print(f"⚠️ Erro ao iniciar GraphQuery no HybridRetriever: {e}")
            self.graph_query_service = None

    def search(self, query: str, top_k: int = 3):
        """
        Realiza a busca paralela: Vetor (Similaridade) + Grafo (Resumos de Comunidade).
        """
        results = {
            "vector_results": [],
            "graph_results": []
        }

        # --- BUSCA A: VETORIAL (Detalhes Locais) ---
        if self.vector_collection:
            print("   ↳ 🔍 Consultando ChromaDB (Vetor)...")
            try:
                vect_res = self.vector_collection.query(
                    query_texts=[query],
                    n_results=top_k
                )
                
                # Extrai a lista flat de documentos
                if vect_res and vect_res['documents']:
                    chunks = vect_res['documents'][0]
                    results["vector_results"] = chunks
                    print(f"     ✅ Encontrados {len(chunks)} chunks vetoriais.")
                else:
                    print("     ⚠️ Nenhum resultado vetorial encontrado.")
            except Exception as e:
                print(f"     ❌ Erro na busca vetorial: {e}")

        # --- BUSCA B: GRAFO (Contexto Global - Comunidades) ---
        if self.graph_query_service:
            print("   ↳ 🕸️ Consultando Neo4j (Grafo - Comunidades)...")
            try:
                # Chama o método do livro para pegar resumos
                summaries = self.graph_query_service.list_communities_with_summary()
                
                if summaries:
                    results["graph_results"] = summaries
                    # print(f"     ✅ Encontrados {len(summaries)} resumos de comunidades.")
                else:
                    print("     ✅ Encontrados 0 resumos (Grafo pode não ter Comunidades processadas).")
            except Exception as e:
                print(f"     ❌ Erro na busca em grafo: {e}")

        return results