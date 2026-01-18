import os
import glob
from pypdf import PdfReader # Garanta que pypdf esteja instalado (uv add pypdf)

class ReadFiles:
    def __init__(self):
        pass

    def read_from_dir(self, directory_path):
        """
        Lê todos os arquivos suportados (.txt, .md, .pdf) de um diretório.
        Retorna uma lista de dicionários: [{'content': 'texto...', 'filename': 'nome.pdf'}]
        """
        documents = []
        
        # Extensões que vamos procurar
        extensions = ['*.txt', '*.md', '*.pdf']
        files = []
        
        # Coleta todos os arquivos compatíveis
        for ext in extensions:
            files.extend(glob.glob(os.path.join(directory_path, ext)))
            
        print(f"      Encontrados {len(files)} arquivos em {directory_path}")

        for file_path in files:
            filename = os.path.basename(file_path)
            content = ""
            
            try:
                if file_path.endswith('.pdf'):
                    # Leitura de PDF
                    reader = PdfReader(file_path)
                    for page in reader.pages:
                        content += page.extract_text() + "\n"
                else:
                    # Leitura de Texto/Markdown
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                
                if content.strip(): # Só adiciona se tiver texto
                    documents.append({
                        'content': content,
                        'filename': filename
                    })
                    
            except Exception as e:
                print(f"      ❌ Erro ao ler {filename}: {e}")
                
        return documents