import os
import chromadb
from chromadb.utils import embedding_functions

class SemanticEncoder:
    def __init__(self, collection_name="documentos_rag"):
        """
        Inicializa o encoder para uma coleção específica.
        """
        # Cria a pasta do banco se não existir
        if not os.path.exists("chroma_db"):
            os.makedirs("chroma_db")
            
        self.client = chromadb.PersistentClient(path="chroma_db")
        
        # Função de embedding (pode usar o padrão do Chroma ou outro)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        # Cria ou recupera a coleção específica
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn
        )

    def add_documents(self, documents, metadatas, ids):
        """Adiciona documentos à coleção atual."""
        if not documents:
            return
            
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query_text, n_results=5):
        """Busca na coleção atual."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        # Formata o resultado para ficar mais limpo
        structured_results = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                structured_results.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else 0
                })
                
        return structured_results