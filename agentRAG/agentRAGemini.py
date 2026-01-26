# Nome do Arquivo: agentRAGemini.py (DENTRO DA PASTA agentRAG)
"""
OBJETIVO:
Implementação do Agente Roteador usando a tecnologia Google Gemini.

IMPORTÂNCIA NO SISTEMA:
- Atua como o "Porteiro Inteligente".
- Recebe a pergunta bruta e o histórico da conversa.
- Usa o prompt do 'prompts.py' para decidir qual coleção do ChromaDB usar.
- Se a pergunta for "Quais suas aplicações?", ele é quem traduz para 
  "Quais as aplicações dos dados sintéticos?" antes de passar para a busca.
"""

import json
import google.generativeai as genai
from agentRAG.agentRAGAbstract import AgentRAGAbstract
import config
import prompts

class AgentRAGemini(AgentRAGAbstract):
    def __init__(self):
        super().__init__()
        
        # Validação de Segurança
        if not config.GEMINI_API_KEY:
             raise ValueError("GEMINI_API_KEY não encontrada!")
             
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model_name = getattr(config, 'GEMINI_MODEL_NAME', "gemini-2.5-flash")
        self.datasets = config.DATASETS_INFO

    def create_prompt(self, query, history):
        """Monta o prompt injetando o histórico para dar contexto."""
        datasets_desc = ""
        for item in self.datasets:
            datasets_desc += f"- Nome: {item['dataset']}\n  Descrição: {item['description']}\n  Locale: {item['locale']}\n\n"

        # Formata as últimas 4 mensagens para o Agente ter memória recente
        history_text = ""
        if history:
            for msg in history[-4:]:
                role = "User" if msg['role'] == "user" else "Assistant"
                history_text += f"{role}: {msg['content']}\n"

        return prompts.ROUTER_TEMPLATE.format(
            question=query,
            history=history_text,
            datasets_description=datasets_desc
        )

    def query(self, query_text, history=[]):
        """Envia a pergunta + histórico para o Gemini decidir a rota."""
        prompt = self.create_prompt(query_text, history)
        
        model = genai.GenerativeModel(self.model_name)
        result = model.generate_content(prompt)
        
        clean_text = result.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_text)