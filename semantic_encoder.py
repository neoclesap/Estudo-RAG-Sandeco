from chunks import Chunks
from read_files import ReadFiles
from sentence_transformers import SentenceTransformer
import chromadb
import uuid

class SemanticEncoder:
    """
    Constrói a base vetorial e popula o ChromaDB a partir de documentos em um diretório.
    """

    def __init__(
        self,
        docs_dir: str,
        chunk_size: int = 1000, # Ajustado padrão para 1000
        overlap_size: int = 200, # Ajustado padrão para 200
        db_path: str = "./chroma_db",
        collection_name: str = "documentos_rag",
    ) -> None:
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.db_path = db_path
        self.collection_name = collection_name

        # Dependências
        self.rf = ReadFiles()
        self.chunker = Chunks(chunk_size=self.chunk_size, overlap_size=self.overlap_size)
        
        print("⏳ Carregando modelo de IA (isso pode demorar um pouco na primeira vez)...")
        self.modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = None

    def build(self, reset_collection: bool = True, collection_name: str = None) -> dict:
        """
        Lê os documentos, cria chunks, gera embeddings e salva no ChromaDB.
        """
        # Se não passar nome, usa o padrão da classe
        if collection_name is None:
            collection_name = self.collection_name

        # 1) Ler documentos e consolidar em markdown
        print(f"📂 Lendo documentos de '{self.docs_dir}'...")
        mds = self.rf.docs_to_markdown(self.docs_dir)
        
        if not mds.strip():
            print("⚠️ Nenhum conteúdo encontrado nos documentos.")
            return {"status": "vazio"}

        # 2) Criar chunks
        print("✂️ Cortando texto em chunks...")
        text_chunks = self.chunker.create_chunks(mds)
        
        if not text_chunks:
            print("⚠️ Não foi possível criar chunks.")
            return {"status": "erro_chunks"}

        # 3) Gerar embeddings
        print(f"🧠 Gerando vetores para {len(text_chunks)} pedaços...")
        base_vetorial_documentos = self.modelo.encode(text_chunks)
        embeddings = base_vetorial_documentos.tolist()

        # 4) (Re)criar coleção
        if reset_collection:
            try:
                self.client.delete_collection(name=collection_name)
                print(f"🗑️ Coleção antiga '{collection_name}' apagada.")
            except Exception:
                pass # Coleção não existia, segue o jogo

        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "Coleção de chunks de documentos com embeddings"}
            )
        except Exception as e:
            print(f"Erro ao criar coleção: {e}")
            return {"status": "erro_db"}

        # 5) Inserir dados
        print("💾 Salvando no banco de dados...")
        ids = [str(uuid.uuid4()) for _ in range(len(text_chunks))]
        metadatas = [
            {
                "chunk_id": i,
                "chunk_size": len(chunk),
                "source": self.docs_dir,
            }
            for i, chunk in enumerate(text_chunks)
        ]

        # Adiciona em lote para evitar travar se tiver muita coisa
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=text_chunks,
            metadatas=metadatas,
        )

        total = self.collection.count()
        print(f"✅ Sucesso! Salvos {len(text_chunks)} chunks.")
        print(f"📊 Total na coleção '{collection_name}': {total} documentos")

        return {
            "chunks_salvos": len(text_chunks),
            "colecao": collection_name,
            "total_documentos": total,
        }

if __name__ == "__main__":
    # CORREÇÃO: Usando a classe correta (SemanticEncoder) em vez de Retriever
    encoder = SemanticEncoder(
        docs_dir="docs", 
        chunk_size=1000, 
        overlap_size=200,
    )
    
    # Construir base vetorial
    stats = encoder.build(collection_name="documentos_rag")

    # Imprimir estatísticas
    print(stats)