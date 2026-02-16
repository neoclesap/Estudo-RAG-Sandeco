# ==============================================================================
# 📂 NOME DO ARQUIVO: retriever.py (Na Raiz)   (A Busca Vetorial)
# ==============================================================================
# 🎯 OBJETIVO:
#    Responsável pela busca semântica (Retrieval). 
#    1. Conecta no banco vetorial (ChromaDB).
#    2. Converte a pergunta do usuário em vetor (embedding).
#    3. Retorna os trechos de texto (chunks) mais similares.
#
# 📥 INPUTS:
#    - collection_name (str): Nome do dataset (ex: "direito_constitucional").
#    - query_text (str): A pergunta do usuário.
#
# 📤 OUTPUTS:
#    - list: Uma lista de strings contendo os trechos encontrados.
# ==============================================================================

import sys
import chromadb
from chromadb.utils import embedding_functions
import config  # Importa configurações centralizadas (config.py)

class Retriever:
    def __init__(self, collection_name=None):
        """
        Inicializa a conexão com o banco ChromaDB.
        Nota: collection_name pode ser passado aqui ou no método search.
        """
        self.collection_name = collection_name
        self.db_path = config.CHROMA_DB_PATH
        self.client = None
        self.collection = None
        self.ef = None
        self._initialize()

    def _initialize(self):
        """Configura cliente Chroma e função de embedding."""
        try:
            # Conecta ao ChromaDB (modo persistente em disco)
            self.client = chromadb.PersistentClient(path=self.db_path)
            
            # Define o modelo de embedding (Local - HuggingFace)
            # Deve ser o mesmo usado na indexação (semantic_encoder)
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="paraphrase-multilingual-MiniLM-L12-v2"
            )
            
            # Se um nome de coleção foi passado na inicialização, conecta agora
            if self.collection_name:
                self._load_collection(self.collection_name)
            
        except Exception as e:
            print(f"❌ Erro ao inicializar Retriever: {e}")

    def _load_collection(self, name):
        """Carrega uma coleção específica."""
        try:
            self.collection = self.client.get_collection(
                name=name, 
                embedding_function=self.ef
            )
            # print(f"🔍 Conectado à coleção '{name}'") # (Opcional: verboso)
        except Exception as e:
            print(f"⚠️ Erro ao carregar coleção '{name}': {e}")
            self.collection = None

    def search(self, query_text, collection_name=None, n_results=5):
        """
        Realiza a busca vetorial.
        """
        try:
            # Permite trocar de coleção dinamicamente na hora da busca
            if collection_name and collection_name != self.collection_name:
                self.collection_name = collection_name
                self._load_collection(collection_name)

            if not self.collection:
                print("⚠️ Nenhuma coleção carregada para busca.")
                return []

            # Executa a query no Chroma
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results
            )
            
            # O Chroma retorna: {'documents': [['texto1', 'texto2']], ...}
            # Retornamos a lista plana de documentos
            if results and results['documents']:
                return results['documents'][0]
            
            return []
            
        except Exception as e:
            print(f"❌ Erro na busca vetorial: {e}")
            return []