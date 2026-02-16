# ==============================================================================
# 📂 NOME DO ARQUIVO: graphRAG/neo4j_connector.py (A Conexão)
# ==============================================================================
# 🎯 OBJETIVO:
#    Gerenciar a conexão segura com o banco de dados Neo4j (Singleton).
#    Garante que só exista uma conexão aberta para economizar recursos.
#
# 📥 INPUTS:
#    - Variáveis de ambiente (.env): NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD.
#
# 📤 OUTPUTS:
#    - Driver do Neo4j conectado.
# ==============================================================================

import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

class Neo4jConnector:
    _driver = None # Variável estática para guardar a conexão

    @staticmethod
    def get_graph_driver():
        """
        Retorna a instância do driver. Se não existir, cria uma nova.
        """
        if Neo4jConnector._driver is None:
            uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            username = os.getenv("NEO4J_USERNAME", "neo4j")
            password = os.getenv("NEO4J_PASSWORD")

            if not password:
                raise ValueError("❌ ERRO: NEO4J_PASSWORD não encontrada no .env")

            try:
                # Cria a conexão
                Neo4jConnector._driver = GraphDatabase.driver(uri, auth=(username, password))
                Neo4jConnector._driver.verify_connectivity()
                print(f"✅ Conexão Neo4j estabelecida: {uri}")
            except Exception as e:
                print(f"❌ Falha na conexão Neo4j: {e}")
                raise e
        
        return Neo4jConnector._driver

    @staticmethod
    def close():
        """Fecha a conexão com o banco de forma graciosa."""
        if Neo4jConnector._driver is not None:
            Neo4jConnector._driver.close()
            Neo4jConnector._driver = None
            print("🔒 Conexão Neo4j fechada.")