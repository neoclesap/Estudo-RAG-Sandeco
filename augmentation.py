from memory import Memory

class Augmentation:
    def __init__(self, talk_id="user-default"):
        self.talk_id = talk_id
        self.memory = Memory()
        self.prompt = ""

    def generate_prompt(self, query_text, chunks):
        # 1. Recupera o histórico do Redis
        # Nota: O Redis devolve do MAIS NOVO para o MAIS ANTIGO (LIFO)
        history_data = self.memory.get_conversation(self.talk_id)
        
        history_str = ""
        
        if history_data:
            history_str = "\nHISTÓRICO DA CONVERSA (Cronológico):\n"
            
            # --- CORREÇÃO VITAL PARA O RACIOCÍNIO ---
            # Como o Redis guarda [Novo, Velho], precisamos inverter [::-1]
            # para o LLM ler [Velho, Novo]. Sem isso, ele confunde as referências!
            for msg in history_data[::-1]:
                role = "User" if msg['role'] == "user" else "Assistant"
                history_str += f"{role}: {msg['content']}\n"

        # --- DEBUG NO TERMINAL (Para você ver o que o LLM vê) ---
        print("\n=== 🕵️‍♂️ DEBUG: MEMÓRIA QUE O AGENTE VAI LER ===")
        print(history_str)
        print("===============================================\n")

        chunks_formatados = "\n\n".join(chunks)

        self.prompt = f"""
        Responda em pt-br e em markdown.
        
        <contexto>
        {chunks_formatados}
        </contexto>

        <historico>
        {history_str}
        </historico>

        <pergunta>
        {query_text}
        </pergunta>

        Instruções:
        1. Use o <contexto> para responder à <pergunta>.
        2. Use o <historico> para resolver referências (ex: "o terceiro item", "aquilo", "ele").
        3. Se a resposta estiver no histórico, use-a.
        """
        return self.prompt

    def add_memory(self, user_query, llm_response):
        """
        Salva a interação no Redis.
        Ordem de inserção: User depois System.
        Como o Memory usa insert(0), a lista no Redis ficará: [System, User, ...]
        Isso mantém o par mais recente no topo.
        """
        print(f"💾 Salvando memória no Redis (ID: {self.talk_id})...")
        try:
            # 1. Salva o que o usuário disse
            self.memory.add_memory(self.talk_id, "user", user_query)
            
            # 2. Salva o que o sistema respondeu
            self.memory.add_memory(self.talk_id, "system", llm_response)
            
            print("✅ Memória atualizada com sucesso!")
            return True
        except Exception as e:
            print(f"❌ ERRO CRÍTICO ao salvar memória: {e}")
            return False