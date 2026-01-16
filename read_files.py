import os
from dotenv import load_dotenv
from markitdown import MarkItDown
from openai import OpenAI

# 1. Carrega as chaves do arquivo .env
load_dotenv()

class ReadFiles:
    def __init__(self):
        # 2. Inicializa o cliente da OpenAI (Agora vai funcionar!)
        try:
            self.client = OpenAI() # Pega a OPENAI_API_KEY do .env automaticamente
        except Exception as e:
            print(f"❌ Erro ao inicializar OpenAI: {e}")
            raise e

        # 3. Configura a ferramenta de leitura de Texto
        self.md_tool = MarkItDown(enable_plugins=True)
        
        # 4. Configura a ferramenta de Visão (Descrição de imagens com GPT-4o)
        self.md_tool_vision = MarkItDown(
            llm_client=self.client,
            llm_model="gpt-4o-mini", 
            llm_prompt="Descreva esta imagem detalhadamente em pt-br para fins de indexação e busca.",
            enable_plugins=True
        )

        self.TEXT_EXTENSIONS = {
            'pdf', 'doc', 'docx', 'xls', 'xlsx', 'ppt', 'pptx', 
            'csv', 'txt', 'json', 'xml', 'html', 'htm', 'yaml'
        }
        self.IMAGE_EXTENSIONS = {
            'jpg', 'png', 'jpeg', 'gif', 'bmp', 'webp', 'svg', 'tiff', 'ico'
        }

    def docs_to_markdown(self, dir_path):
        # Garante que a pasta markdown de saída existe
        if not os.path.exists("markdown"):
            os.makedirs("markdown")
            
        docs = self.read_dir(dir_path)
        print(f"📂 Encontrados {len(docs)} arquivos na pasta '{dir_path}'.")

        for file in docs:
            file_path = os.path.join(dir_path, file)
            
            try:
                extension = file.split('.')[-1].lower()
            except IndexError:
                continue 

            result = None

            # Processamento de Texto
            if extension in self.TEXT_EXTENSIONS:
                print(f"📄 Processando Texto: {file}...")
                try:
                    result = self.md_tool.convert(file_path)
                except Exception as e:
                    print(f"❌ Erro ao ler {file}: {e}")
                            
            # Processamento de Imagens (Agora ATIVO!)
            elif extension in self.IMAGE_EXTENSIONS:
                print(f"🖼️ Analisando Imagem (Vision): {file}...")
                try:
                    result = self.md_tool_vision.convert(file_path)
                except Exception as e:
                    print(f"❌ Erro ao analisar imagem {file}: {e}")
            
            # Salva o resultado
            if result:
                filename_without_ext = os.path.splitext(file)[0]
                md_path = os.path.join("markdown", filename_without_ext + ".md")
                
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(result.text_content)
            
        # Consolida tudo num único texto para retorno
        md_content = ""
        if os.path.exists("markdown"):
            for file in os.listdir("markdown"):
                if file.endswith(".md"): 
                    with open(os.path.join("markdown", file), "r", encoding="utf-8") as f:
                        md_content += f.read() + "\n\n"
        
        return md_content
    
    def read_dir(self, dir_path):
        if not os.path.exists(dir_path):
            print(f"⚠️ A pasta '{dir_path}' não existe.")
            return []
        files = os.listdir(dir_path)
        return files