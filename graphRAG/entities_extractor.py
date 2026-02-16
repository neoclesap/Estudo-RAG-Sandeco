# ==============================================================================
# 📂 NOME DO ARQUIVO: graphRAG/entities_extractor.py   (O Extrator)
# ==============================================================================
# 🎯 OBJETIVO:
#    Analisar textos e extrair Entidades (Nós) e Relacionamentos (Arestas)
#    conforme o schema definido em 'entities_types.json'.
#    Possui lógica de FAILOVER: Tenta Gemini -> Falha -> Tenta OpenAI.
#
# 📥 INPUTS:
#    - text (str): O trecho do documento PDF a ser analisado.
#
# 📤 OUTPUTS:
#    - dict: Um JSON contendo {"nodes": [...], "edges": [...]}.
# ==============================================================================

import json
import os
from langchain_core.prompts import PromptTemplate
from .generation import Generation  # Importa nossa classe Universal criada acima

class EntityExtractor:
    def __init__(self):
        """
        Carrega o schema de entidades e prepara os motores de IA.
        """
        self.schema = self._load_schema()
        
        # Define a ordem de tentativa (Failover)
        self.providers_chain = ["gemini-1.5-flash", "gpt-4o-mini"]

    def _load_schema(self):
        """
        Lê o arquivo entities_types.json que fica na raiz do projeto.
        """
        try:
            # Sobe um nível (..) para achar a raiz
            base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            file_path = os.path.join(base_path, "entities_types.json")
            
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"❌ Erro crítico ao ler entities_types.json: {e}")
            return {}

    def extract(self, text):
        """
        Executa a extração tentando os modelos na ordem definida.
        """
        entidades_str = json.dumps(self.schema.get("tipos_entidade", {}), indent=2, ensure_ascii=False)
        relacoes_str = json.dumps(self.schema.get("tipos_relacionamento", {}), indent=2, ensure_ascii=False)

        # Prompt otimizado para extração estruturada
        template = f"""
        Você é um especialista em Extração de Conhecimento para GraphRAG.
        
        📚 ENTIDADES ALVO:
        {entidades_str}

        🔗 RELACIONAMENTOS ALVO:
        {relacoes_str}

        🚨 REGRAS:
        1. Retorne APENAS um JSON válido.
        2. Formato: {{"nodes": [{{"id": "Nome", "label": "TIPO"}}], "edges": [{{"source": "A", "target": "B", "type": "RELACAO"}}]}}
        3. Não inclua explicações ou markdown.
        
        TEXTO PARA ANÁLISE:
        {text}
        """

        # Loop de Tentativa (Failover)
        for model_name in self.providers_chain:
            try:
                # Instancia o gerador com o modelo da vez
                gen_engine = Generation(model_name=model_name)
                
                # Gera a resposta
                response_text = gen_engine.generate(template)
                
                # Tenta converter o texto limpo em JSON Python
                data = json.loads(response_text)
                return data # Se der certo, retorna e encerra

            except Exception as e:
                print(f"⚠️ Falha na extração com {model_name}: {e}")
                print("🔄 Tentando próximo modelo...")
                continue 

        # Se todos falharem
        print("❌ CRÍTICO: Todos os modelos falharam na extração.")
        return {"nodes": [], "edges": []}

# --- Bloco de Teste ---
if __name__ == "__main__":
    extrator = EntityExtractor()
    print(extrator.extract("Sandeco ensina Inteligência Artificial no YouTube."))