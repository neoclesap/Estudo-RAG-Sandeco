from memory import Memory

class Augmentation:
    def __init__(self, talk_id):
        self.talk_id = talk_id
        # Inicializa a memória conectada ao Redis
        self.memory = Memory()
        self.prompt = ""

    def generate_prompt(self, query_text, chunks):
        separador = "\n"
        
        # 1. Formata os chunks (Conhecimento)
        chunks_formatados = ""
        if chunks:
            for chunk in chunks:
                texto = chunk.get('text', '')
                chunks_formatados += f"{texto}\n\n"

        # 2. Recupera histórico do Redis
        historico_lista = self.memory.get_conversation(self.talk_id)
        historico_formatado = ""
        
        if historico_lista:
            # O Redis salva a mais nova no índice 0. 
            # Pegamos as 6 últimas e invertemos [::-1] para ficar cronológico (Antiga -> Nova)
            recentes = historico_lista[:6][::-1]
            for msg in recentes:
                role = "USER" if msg['role'] == 'user' else "SYSTEM"
                historico_formatado += f"{role}: {msg['content']}\n"
        else:
            historico_formatado = "Nenhum histórico anterior."

        # 3. Monta o Prompt Final (Estrutura do Livro - Pág 57/58)
        self.prompt = f"""
Responda em pt-br e em markdown.
Abaixo está a query do usuário delimitada por <query>.
Use apenas o conhecimento dos chunks delimitados por <chunks>.
Tenha em mente o histórico das conversas anteriores delimitado por <historico>.

Combine as informações para responder a query de forma unificada.
A prioridade das informações são: 1. Query, 2. Chunks, 3. Histórico.

Se o conhecimento não for suficiente, responda apenas que não tem conhecimento suficiente.

<chunks>
{chunks_formatados}
</chunks>

<historico>
{historico_formatado}
</historico>

<query>
{query_text}
</query>
"""
        return self.prompt

    def add_memory(self, user_query, llm_response):
        # Salva a interação (Pergunta + Resposta) no Redis
        try:
            self.memory.add_memory(self.talk_id, "user", user_query)
            self.memory.add_memory(self.talk_id, "system", llm_response)
            return True
        except Exception as e:
            print(f"Erro ao salvar memória: {e}")
            return False