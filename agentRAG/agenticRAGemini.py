import os
import json
import re
from google import genai
from dotenv import load_dotenv
from .agentRAGAbstract import AgentRAGAbstract

load_dotenv()

class AgentRAGemini(AgentRAGAbstract):
    
    def __init__(self):
        super().__init__()
        self.model = "gemini-2.0-flash-exp"
        self.client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

    def create_prompt(self):
        dataset_info = ""
        for dataset in self.datasets.datasets:
            dataset_info += f"- Dataset: {dataset['dataset']} | Descrição: {dataset['description']} | Locale: {dataset['locale']}\n"

        instructions = f"""
        Abaixo estão os datasets disponíveis:
        {dataset_info}
        
        Retorne APENAS um JSON com:
        - dataset_name: o nome técnico do dataset escolhido.
        - locale: o locale do dataset.
        - query: a pergunta refinada (contextualizada e traduzida).

        Exemplo de saída:
        {{"dataset_name": "direito_constitucional", "locale": "pt-br", "query": "o que é a CF?"}}
        """
        return instructions

    def query(self, query, history_str=""):
        instructions = self.create_prompt()
        
        # O Pulo do Gato: O Agente agora recebe o histórico para entender referências
        contextualized_prompt = f"""
        Você é um Roteador Inteligente de RAG.
        
        HISTÓRICO DA CONVERSA:
        {history_str}
        
        PERGUNTA ATUAL: 
        "{query}"
        
        TAREFA:
        1. Se a "PERGUNTA ATUAL" usar termos como "isso", "eles", "o primeiro", consulte o "HISTÓRICO" para entender do que o usuário está falando.
        2. Reescreva a pergunta de forma completa no campo 'query' do JSON para que o buscador encontre o assunto correto.
        
        {instructions}
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contextualized_prompt,
                config={'response_mime_type': 'application/json'}
            )
            
            text_response = response.text
            match = re.search(r'\{.*\}', text_response, re.DOTALL)
            if match:
                return json.loads(match.group())
            return json.loads(text_response)

        except Exception as e:
            print(f"ERRO DE AGENTE: {e}")
            return {"dataset_name": None, "locale": None, "query": query}