import chromadb
from sentence_transformers import SentenceTransformer
import sys

class Retriever:
    # A MÁGICA ESTÁ AQUI: Adicionamos 'collection_name' no __init__
    def __init__(self, db_path="./chroma_db", collection_name="synthetic_dataset"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.model = None
        self._initialize()

    def _initialize(self):
        try:
            print("Carregando modelo de embeddings...")
            self.client = chromadb.PersistentClient(path=self.db_path)
            
            # Tenta pegar a coleção com o nome que o Agente mandou
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
                print(f"✅ Conectado à coleção: {self.collection_name}")
            except Exception as e:
                print(f"❌ Erro ao conectar na coleção '{self.collection_name}': {e}")
                # Dica: Se der este erro, provavelmente precisa rodar a ingestão novamente
                sys.exit(1)
            
            # 🔄 MODELO DE EMBEDDING (LOCAL):
            # Este modelo roda na sua CPU/GPU. Não gasta API Key.
            self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            
        except Exception as e:
            print(f"Erro fatal ao inicializar o ChromaDB: {e}")
            sys.exit(1)

    def search(self, query_text, n_results=5, show_metadata=False):
        try:
            if not self.collection:
                print("Coleção não inicializada.")
                return []
                
            query_embedding = self.model.encode([query_text])
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=n_results,
                include=['documents', 'distances', 'metadatas']
            )
            return results['documents'][0]
        except Exception as e:
            print(f"Erro na busca: {e}")
            return []