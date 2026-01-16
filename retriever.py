import chromadb
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, db_path="./chroma_db", collection_name="documentos_rag"):
        """
        Inicializa o sistema de query RAG.
        Args:
            db_path (str): Caminho para o banco ChromaDB
            collection_name (str): Nome da coleção (deve ser o mesmo do SemanticEncoder)
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.modelo = None
        
        self._initialize()
    
    def _initialize(self):
        """Inicializa o cliente ChromaDB e carrega o modelo."""
        try:
            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_collection(name=self.collection_name)
            
            # Carregar modelo de embeddings (o mesmo usado na criação)
            # Nota: Em produção, idealmente carregamos isso fora da classe para cachear
            self.modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            
            print(f"✅ Retriever conectado à coleção '{self.collection_name}'")
            
        except Exception as e:
            print(f"⚠️ Aviso no Retriever: {e}")
            print("Dica: Verifique se você já rodou a indexação (SemanticEncoder) primeiro.")
    
    def search(self, query_text, n_results=5):
        """
        Busca documentos similares e retorna formato estruturado.
        """
        if not self.collection or not self.modelo:
            print("❌ Erro: Retriever não inicializado corretamente.")
            return []

        try:
            # Gerar embedding da query
            query_embedding = self.modelo.encode([query_text])
            
            # Buscar no ChromaDB
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=n_results,
                include=['documents', 'distances', 'metadatas']
            )
            
            # Formatar o retorno para ser mais útil (Texto + Fonte)
            structured_results = []
            
            if results['documents']:
                # Itera sobre os resultados (o Chroma retorna lista de listas)
                for i in range(len(results['documents'][0])):
                    doc_text = results['documents'][0][i]
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    distance = results['distances'][0][i] if results['distances'] else 0
                    
                    structured_results.append({
                        'text': doc_text,
                        'source': metadata.get('source', 'Desconhecido'),
                        'chunk_id': metadata.get('chunk_id', '?'),
                        'score': distance # Quanto menor, mais similar (em distância euclidiana)
                    })
            
            return structured_results
            
        except Exception as e:
            print(f"❌ Erro na busca: {e}")
            return []