# Nome do Arquivo: agentRAGOpenAI.py (DENTRO DA PASTA agentRAG)
"""
OBJETIVO:
Implementação do Agente Roteador usando a tecnologia OpenAI (GPT).

IMPORTÂNCIA NO SISTEMA:
- Serve como SISTEMA DE REDUNDÂNCIA (Failover).
- Se o Gemini cair, o 'app.py' aciona este arquivo.
- Mantém a mesma lógica de ler histórico e reescrever queries, garantindo
  que o usuário não perceba queda na qualidade da inteligência ao trocar de provedor.
"""

import json
from openai import OpenAI
from agentRAG.agentRAGAbstract import AgentRAGAbstract
import config
import prompts

class AgentRAGOpenAI(AgentRAGAbstract):
    def __init__(self):
        super().__init__()
        
        if not config.OPENAI_API_KEY:
             print("⚠️ AVISO: OPENAI_API_KEY não configurada!")
             self.client = None
        else:
             self.client = OpenAI(api_key=config.OPENAI_API_KEY)
            
        self.model_name = config.OPENAI_MODEL_NAME
        self.datasets = config.DATASETS_INFO

    def create_prompt(self, query, history):
        """Monta o prompt injetando o histórico (igual ao Gemini)."""
        datasets_desc = ""
        for item in self.datasets:
            datasets_desc += f"- Nome: {item['dataset']}\n  Descrição: {item['description']}\n  Locale: {item['locale']}\n\n"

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
        """Executa a decisão de roteamento via GPT."""
        if not self.client:
            raise Exception("Chave da OpenAI não foi configurada no .env")

        try:
            prompt = self.create_prompt(query_text, history)
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0
            )
            
            content = response.choices[0].message.content
            clean_text = content.replace("```json", "").replace("```", "").strip()
            
            return json.loads(clean_text)
            
        except Exception as e:
            print(f"❌ Erro no Agente OpenAI: {e}")
            # Fallback de segurança para a primeira base
            return {
                "dataset_name": self.datasets[0]['dataset'],
                "query": query_text,
                "locale": self.datasets[0]['locale']
            }