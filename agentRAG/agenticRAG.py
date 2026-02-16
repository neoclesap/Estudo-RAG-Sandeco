# ==============================================================================
# 📂 NOME DO ARQUIVO: agentRAG/agenticRAG.py
# ==============================================================================
# 🎯 OBJETIVO:
#    O GERENTE DO AGENTE.
#    Ele é a interface pública que o main_busca.py chama.
#    Ele delega a inteligência para o router_llm.py.
# ==============================================================================

import os
import sys

# Importa a nova classe refatorada
from .router_llm import RouterLLM

class AgentRAG:
    def __init__(self):
        """
        Inicializa o Agente RAG.
        Cria uma instância do RouterLLM para tomar decisões.
        """
        self.router = RouterLLM()

    def determine_dataset(self, question: str):
        """
        Recebe a pergunta, consulta o Roteador e retorna o dataset escolhido.
        """
        print("🧠 Agente analisando qual dataset usar...")
        
        # O RouterLLM já retorna um dicionário (JSON) pronto
        decision = self.router.query(question)
        
        # Extrai as informações
        dataset = decision.get("dataset_name", "synthetic_dataset")
        reasoning = decision.get("reasoning", "Padrão por segurança")
        
        print(f"🎯 Dataset Definido: {dataset}")
        print(f"📝 Motivo: {reasoning}")
        
        return dataset