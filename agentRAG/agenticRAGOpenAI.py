import os
import json
# 🔄 PONTO DE TROCA DE LLM (IMPORT):
# Para Gemini: from google import genai
from openai import OpenAI
from dotenv import load_dotenv
from .agentRAGAbstract import AgentRAGAbstract

load_dotenv()

class AgentRAGOpenAI(AgentRAGAbstract):
    
    def __init__(self):
        super().__init__()
        # 🔄 PONTO DE TROCA DE LLM (CLIENT E MODELO):
        # Para Gemini:
        # self.client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))
        # self.model = "gemini-1.5-flash"
        
        # Configuração Atual (OpenAI):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = "gpt-4o-mini" 

    def create_prompt(self, query, history_str=""):
        dataset_info = ""
        for dataset in self.datasets.datasets:
            dataset_info += f"- Nome técnico: {dataset['dataset']} | Descrição: {dataset['description']} | Idioma: {dataset['locale']}\n"

        history_context = ""
        if history_str:
            history_context = f"""
        HISTÓRICO DA CONVERSA:
        {history_str}
        """

        system_prompt = f"""
        Você é um Roteador Inteligente de RAG.
        
        {history_context}
        
        Datasets Disponíveis:
        {dataset_info}
        
        SUA MISSÃO:
        1. Analise o HISTÓRICO (se houver) para entender do que o usuário está falando (resolva referências como "isso", "ele", "o anterior").
        2. Analise a pergunta atual: "{query}".
        3. Escolha o dataset que melhor se encaixa no contexto.
        4. Reescreva a pergunta no campo 'query' para ser completa e explícita.
        5. Retorne APENAS um JSON puro.
        
        Formato de Saída (JSON):
        {{
            "dataset_name": "nome_tecnico_do_dataset",
            "locale": "idioma_ex: pt-br",
            "query": "pergunta contextualizada e traduzida"
        }}
        """
        return system_prompt

    def query(self, query, history_str=""):
        system_prompt = self.create_prompt(query, history_str)
        
        try:
            # 🔄 PONTO DE TROCA DE LLM (CHAMADA):
            # Para Gemini, a sintaxe é self.client.models.generate_content(...)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                # Recurso exclusivo da OpenAI que garante JSON sem precisar de Regex
                response_format={"type": "json_object"}, 
                temperature=0
            )
            
            content = response.choices[0].message.content
            return json.loads(content)
            
        except Exception as e:
            print(f"Erro no Agente OpenAI: {e}")
            # Retorna None para o app.py tratar o erro
            return {"dataset_name": None, "locale": None, "query": query}