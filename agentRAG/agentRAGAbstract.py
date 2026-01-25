from abc import ABC, abstractmethod
import sys
import os

# Adiciona o diretório raiz ao path para conseguir importar 'datasets'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from datasets import Datasets
except ImportError:
    # Fallback caso a execução não esteja na raiz
    from datasets import Datasets

class AgentRAGAbstract(ABC):
    def __init__(self):
        # Inicializa os datasets para que o agente saiba o que tem disponível
        self.datasets = Datasets()

    @abstractmethod
    def query(self, query):
        pass