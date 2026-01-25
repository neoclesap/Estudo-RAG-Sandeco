# Nome do Arquivo: agenticRAGemini.py (Dentro da pasta agentRAG)
"""
OBJETIVO:
Este é o "Cérebro Roteador" (versão Gemini).
Ele recebe a pergunta do usuário e decide qual é o melhor dataset
(jurídico, técnico, etc.) consultando a lista que está no config.py.
"""

import json
import google.generativeai as genai
from agentRAG.agentRAGAbstract import AgentRAGAbstract
import config   # <--- AQUI: Ele importa o "Mapa do Prédio"
import prompts  # <--- AQUI: Ele importa o "Manual de Instruções"

class AgentRAGemini(AgentRAGAbstract):
    def __init__(self):
        # 1. Inicializa a estrutura básica
        super().__init__()
        
        # 2. Configura a credencial (Crachá) usando o que está no config
        if not config.GEMINI_API_KEY:
             print("⚠️ AVISO: GEMINI_API_KEY não encontrada no config!")
             
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model_name = config.MODEL_NAME
        
        # 3. Lê quais salas existem no prédio (Datasets)
        # Ele não "chuta" mais as salas, ele lê a lista oficial do config.py
        self.datasets = config.DATASETS_INFO

    def create_prompt(self, query):
        """
        Esta função prepara o texto que será enviado para o Gemini pensar.
        Ela junta a pergunta do usuário com a lista de salas disponíveis.
        """
        
        # Monta a lista de salas em texto formatado
        # Exemplo: "- Nome: direito... Descrição: leis..."
        datasets_desc = ""
        for item in self.datasets:
            datasets_desc += f"- Nome: {item['dataset']}\n  Descrição: {item['description']}\n  Locale: {item['locale']}\n\n"

        # Pega o modelo de texto pronto lá do prompts.py e preenche as lacunas
        return prompts.ROUTER_TEMPLATE.format(
            query=query,
            datasets_description=datasets_desc
        )

    def query(self, query_text):
        """
        Esta é a função que efetivamente pergunta para a IA.
        """
        try:
            # 1. Cria o pedido
            prompt = self.create_prompt(query_text)
            
            # 2. Chama o Gemini
            model = genai.GenerativeModel(self.model_name)
            result = model.generate_content(prompt)
            
            # 3. Limpa a resposta (Tira sujeiras como ```json)
            clean_text = result.text.replace("```json", "").replace("```", "").strip()
            
            # 4. Devolve a resposta em formato de dados (JSON)
            return json.loads(clean_text)
            
        except Exception as e:
            print(f"❌ Erro no Agente Gemini: {e}")
            
            # --- PLANO DE EMERGÊNCIA SIMPLES ---
            # Se a IA falhar (sem cota, internet caiu), ele não trava.
            # Ele encaminha para a primeira sala da lista (ex: dataset sintético).
            # (Futuramente, aqui entrará a chamada para a OpenAI)
            fallback_dataset = self.datasets[0]
            
            return {
                "dataset_name": fallback_dataset['dataset'],
                "query": query_text,
                "locale": fallback_dataset['locale']
            }