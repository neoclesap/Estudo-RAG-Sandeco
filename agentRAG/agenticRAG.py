# Correção: O nome da classe no livro é AgentRAGemini (sem 'ic' no meio do nome da classe)
from .agenticRAGemini import AgentRAGemini

class AgentRAG:
    def __init__(self):
        # Instancia a classe com o nome correto
        self.agent = AgentRAGemini()

    def query(self, query: str):
        return self.agent.query(query)