from agentRAG.agenticRAGemini import AgentRAGemini

class AgentRAG:
    def __init__(self):
        # Inicializa o agente Gemini
        self.agent = AgentRAGemini()
    
    def query(self, query: str) -> dict:
        return self.agent.query(query)