# ==============================================================================
# 📂 NOME DO ARQUIVO: graph_query/graph_queries.py
# ==============================================================================
# 🎯 OBJETIVO:
#    Executar consultas Cypher específicas no Neo4j para recuperar contextos.
#    Baseado no Código 6.3 do livro (Pág. 113).
#    Foca em recuperar 'Resumos de Comunidades' para enriquecer o RAG.
# ==============================================================================
# 📥 INPUTS:
#    - N/A (Usa a conexão Singleton do Neo4jConnector).
#
# 📤 OUTPUTS:
#    - Lista de strings contendo os resumos das comunidades encontradas.
# ==============================================================================

import sys
import os

# Adiciona o diretório pai ao path para garantir importação correta dos módulos irmãos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphRAG.neo4j_connector import Neo4jConnector

class GraphQuery:
    def __init__(self):
        """
        Inicializa a classe obtendo a instância única do driver do Neo4j.
        """
        self.driver = Neo4jConnector.get_graph_driver()

    def list_communities_with_summary(self):
        """
        Recupera os resumos (summaries) das comunidades processadas no Grafo.
        Essa abordagem (GraphRAG) permite entender o contexto global dos temas.
        
        Returns:
            list: Lista de textos (resumos).
        """
        query = "MATCH (c:Community) RETURN c.id, c.summary"
        summaries = []
        
        try:
            with self.driver.session() as session:
                result = session.run(query)
                # Itera sobre os registros retornados pelo Neo4j
                for record in result:
                    summary = record["c.summary"]
                    if summary:
                        summaries.append(summary)
            
            # Log didático para vermos o que veio do grafo
            # print(f"   (GraphQuery) Resumos de comunidades recuperados: {len(summaries)}")
            return summaries

        except Exception as e:
            print(f"❌ Erro ao consultar comunidades no Neo4j: {e}")
            return []