import json
import os
from google import genai
from dotenv import load_dotenv
from datasets import Datasets

class AgentRAGemini:
    # AQUI ESTÁ A MUDANÇA: O padrão agora é o modelo que funcionou
    def __init__(self, model="gemini-flash-latest"):
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        
        datasets = Datasets()
        self.topics = datasets.get_datasets_topics()

    def query(self, question: str):
        prompt = f"""
        Você é um assistente especializado em classificação de perguntas para sistemas RAG.
        Sua tarefa é analisar a pergunta do usuário e determinar qual o melhor dataset para buscar a resposta.
        
        Os datasets disponíveis e seus temas são:
        {self.topics}
        
        Responda ESTRITAMENTE no formato JSON:
        {{
            "dataset_name": "nome_do_dataset_escolhido",
            "confidence": 0.9,
            "reasoning": "explicação breve do motivo"
        }}
        
        Pergunta do usuário: "{question}"
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={'response_mime_type': 'application/json'}
            )
            return json.loads(response.text)
            
        except Exception as e:
            # Mantemos o fallback para garantir robustez
            print(f"⚠️ Erro no Router Gemini: {e}")
            return {
                "dataset_name": "direito_constitucional", 
                "confidence": 0.0, 
                "reasoning": "Erro na classificação - Fallback forçado"
            }