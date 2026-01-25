# Nome do Arquivo: retriever.py
"""
OBJETIVO:
Responsável pela busca (Retrieval). Ele conecta no banco vetorial (ChromaDB),
transforma a pergunta do usuário em números (embedding) e encontra os
trechos de texto (chunks) mais parecidos.
"""

import sys
import chromadb
from chromadb.utils import embedding_functions
import config  # <--- Importando nossas configurações centralizadas

class Retriever:
    def __init__(self, collection_name):
        self.collection_name = collection_name
        self.db_path = config.CHROMA_DB_PATH
        self.client = None
        self.collection = None
        self.ef = None
        self._initialize()

    def _initialize(self):
        try:
            # Conecta ao ChromaDB usando o caminho do config.py
            self.client = chromadb.PersistentClient(path=self.db_path)
            
            # Define a função de embedding (usa modelo local para economizar)
            # Nota: Mantemos este hardcoded por enquanto pois é específico do Chroma
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="paraphrase-multilingual-MiniLM-L12-v2"
            )
            
            # Obtém a coleção específica (ex: direito ou sintético)
            self.collection = self.client.get_collection(
                name=self.collection_name, 
                embedding_function=self.ef
            )
            print(f"   🔍 Conectado à coleção '{self.collection_name}' (Docs: {self.collection.count()})")
            
        except Exception as e:
            print(f"❌ Erro ao inicializar Retriever: {e}")
            # Em produção, poderíamos logar isso em vez de sair, mas para dev está ok
            # sys.exit(1) 

    def search(self, query_text, n_results=5):
        """Busca os top-k chunks mais similares à pergunta"""
        try:
            if not self.collection:
                print("⚠️ Coleção não inicializada.")
                return []

            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results
            )
            # Retorna apenas a lista de textos (documents)
            # O Chroma retorna uma lista de listas, por isso pegamos o [0]
            return results['documents'][0]
            
        except Exception as e:
            print(f"❌ Erro na busca: {e}")
            return []