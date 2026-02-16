# ==============================================================================
# 📂 NOME DO ARQUIVO: graphRAG/graph_builder.py (O Construtor)
# ==============================================================================
# 🎯 OBJETIVO:
#    Receber o JSON com nós/arestas e executar os comandos Cypher para
#    persistir esses dados no Neo4j.
#
# 📥 INPUTS:
#    - data (dict): JSON com a estrutura {"nodes": [], "edges": []}.
#
# 📤 OUTPUTS:
#    - Gravação no banco de dados.
# ==============================================================================

from .neo4j_connector import Neo4jConnector

class GraphBuilder:
    def __init__(self):
        """Obtém o driver do conector."""
        self.driver = Neo4jConnector.get_graph_driver()

    def clear_database(self):
        """⚠️ PERIGO: Apaga todos os dados do banco."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            print("🧹 Banco de dados limpo.")

    def create_indexes(self):
        """Cria constraints para garantir que IDs sejam únicos."""
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")
            print("⚡ Índices verificados.")

    def build_graph(self, data):
        """
        Processa a lista de nós e arestas e insere no Neo4j.
        """
        if not data: return

        nodes = data.get("nodes", [])
        edges = data.get("edges", [])

        with self.driver.session() as session:
            # 1. Inserção de Nós
            for node in nodes:
                # Sanitização básica para evitar injeção no Label
                label_seguro = "".join(filter(str.isalnum, node["label"]))
                
                # Cypher query dinâmica
                cypher = f"""
                MERGE (n:Entity {{id: $id}})
                SET n.label = $label, n:{label_seguro}
                """
                session.run(cypher, id=node["id"], label=node["label"])
            
            print(f"🧱 {len(nodes)} Nós processados.")

            # 2. Inserção de Relacionamentos
            for edge in edges:
                tipo_relacao = "".join(filter(str.isalnum, edge["type"].replace("_", ""))) or "RELACIONADO"
                
                cypher = f"""
                MATCH (a:Entity {{id: $source}})
                MATCH (b:Entity {{id: $target}})
                MERGE (a)-[r:{tipo_relacao}]->(b)
                """
                session.run(cypher, source=edge["source"], target=edge["target"])
            
            print(f"🔗 {len(edges)} Relacionamentos processados.")