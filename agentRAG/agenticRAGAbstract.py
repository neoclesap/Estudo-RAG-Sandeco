from abc import ABC, abstractmethod

class AgenticRAGAbstract(ABC):
    @abstractmethod
    def query(self, query: str) -> dict:
        pass