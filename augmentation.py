# Nome do Arquivo: augmentation.py
"""
OBJETIVO:
Responsável pela montagem do contexto (Augmentation).
Ele atua como um "Chef de Cozinha": pega os ingredientes (chunks do PDF),
pega o tempero (histórico da memória) e a comanda (pergunta do usuário)
para montar o prato (prompt) que será entregue ao modelo.
"""

from memory import Memory
import prompts  # <--- Importando os textos padrão

class Augmentation:
    def __init__(self, talk_id="default"):
        self.talk_id = talk_id
        self.memory = Memory()

    def generate_prompt(self, query_text, chunks):
        """Junta histórico + chunks + pergunta em um único texto"""
        
        # 1. Recupera e inverte o histórico (para ficar cronológico: antigo -> novo)
        history_data = self.memory.get_conversation(self.talk_id)
        history_str = ""
        if history_data:
            # [::-1] inverte a lista pois o Redis grava [Novo, Velho]
            for msg in history_data[::-1]: 
                role = "User" if msg['role'] == "user" else "Assistant"
                history_str += f"{role}: {msg['content']}\n"

        # 2. Formata os chunks recuperados
        chunks_formatados = "\n\n".join(chunks)

        # 3. Preenche o template que está no arquivo prompts.py
        # Usamos .format() para substituir os placeholders {context}, {history}, etc.
        final_prompt = prompts.RAG_TEMPLATE.format(
            context=chunks_formatados,
            history=history_str,
            question=query_text
        )
        
        return final_prompt

    def add_memory(self, user_query, llm_response):
        """Salva a interação no Redis para lembrar depois"""
        try:
            self.memory.add_memory(self.talk_id, "user", user_query)
            self.memory.add_memory(self.talk_id, "system", llm_response)
            return True
        except Exception as e:
            print(f"❌ Erro ao salvar memória: {e}")
            return False

    def generate_general_prompt(self, query_text):
        """Gera prompt para conhecimentos gerais (sem RAG)"""
        history_data = self.memory.get_conversation(self.talk_id)
        history_str = ""
        if history_data:
            for msg in history_data[::-1]:
                role = "User" if msg['role'] == "user" else "Assistant"
                history_str += f"{role}: {msg['content']}\n"
        
        return prompts.GENERAL_TEMPLATE.format(
            history=history_str,
            question=query_text
        )