# ==============================================================================
# 📂 NOME DO ARQUIVO: augmentation.py  (Escriba, Caderno de Anotações)
# ==============================================================================
# 🎯 OBJETIVO (O PAPEL DESTE ARQUIVO):
#    Atuar como o "Escriba" ou "Caderno de Memórias" do sistema.
#
#    Imagine que a Inteligência Artificial tem "perda de memória recente".
#    Assim que ela responde uma pergunta, ela esquece quem você é.
#    
#    A função deste arquivo é:
#    1. Anotar tudo o que você fala (User) e tudo que ela responde (AI).
#    2. Quando você fizer uma nova pergunta, este arquivo entrega o "resumo"
#       da conversa anterior para o Chefe (main_busca.py).
#    É a memória do garçom. Ele anota o que o cliente pediu antes.
#    
#    COMO ELE GUARDA ISSO?
#    - Opção A (Profissional): Usa o Redis (um banco de dados rápido).
#    - Opção B (Quebra-Galho): Usa a memória RAM do computador (se desligar, apaga).
# ==============================================================================
# 📥 INPUTS (O QUE ELE PRECISA PARA COMEÇAR):
#    - session_id (str): É como se fosse o número do "ticket" ou "crachá" do usuário.
#                        Ex: "usuario_joao_01".
#                        Serve para não misturar a conversa do João com a da Maria.
#    - session_id (str): Identificador único da sessão (ex: 'user_123').
#                        Isso permite separar conversas de usuários diferentes.
# 
# 📤 OUTPUTS (O QUE ELE DEVOLVE):
#    - Um histórico completo (lista de textos) do que já foi conversado nessa sessão.
#    - Métodos para adicionar mensagens e recuperar o histórico completo.
# ==============================================================================


import os
import json
import redis
from dotenv import load_dotenv

load_dotenv()

class Memory:
    def __init__(self, session_id: str = "default_session"):
        """
        Inicia o sistema de memória.
        Tenta ligar para o 'depósito de memórias' (Redis).
        Se ninguém atender, ele decide guardar tudo na cabeça mesmo (RAM), 
        sabendo que vai esquecer se o programa fechar.
        
        Args:
            session_id (str): O identificador único da conversa atual.
        """
        self.session_id = session_id
        self.use_redis = False      # Começa assumindo que não temos Redis
        self.local_history = []     # Prepara uma lista vazia na RAM (Plano B)

        # Busca o endereço do Redis no arquivo de configuração (.env)
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = os.getenv("REDIS_PORT", "6379")
        
        try:
            # Tenta conectar no Redis (Plano A - O Ideal)
            self.client = redis.Redis(
                host=redis_host, 
                port=int(redis_port), 
                decode_responses=True # Já traduz os dados de 'bytes' para texto legível
            )
            
            # Faz um teste de conexão (PING)
            if self.client.ping():
                self.use_redis = True
                print("   (Memory) ✅ Conectado ao banco de memória (Redis)!")
        except Exception as e:
            # Se der erro, avisa e ativa o Plano B (RAM)
            print(f"   (Memory) ⚠️ Redis não encontrado. Usando memória temporária (RAM). Erro: {e}")
            self.use_redis = False

    def get_session_history(self):
        """
        O Chefe pergunta: "O que nós conversamos até agora?"
        Este método busca tudo o que está gravado.
        
        Returns:
            list: Uma lista com todas as falas (User + AI).
        """
        if self.use_redis:
            try:
                # Vai no Redis e pede a lista completa (do item 0 até o último -1)
                raw_data = self.client.lrange(self.session_id, 0, -1)
                # O Redis guarda texto puro, aqui convertemos de volta para formato de dados (JSON)
                return [json.loads(msg) for msg in raw_data]
            except Exception as e:
                print(f"   (Memory) ❌ Erro ao ler do Redis: {e}")
                return []
        else:
            # Se não tem Redis, devolve o que está na lista da memória RAM
            return self.local_history

    def add_user_message(self, message: str):
        """
        Registra o que o USUÁRIO falou.
        Ex: "Grave aí que o usuário perguntou sobre leis."
        """
        msg_obj = {"role": "user", "content": message}
        self._persist_message(msg_obj)

    def add_ai_message(self, message: str):
        """
        Registra o que a INTELIGÊNCIA ARTIFICIAL respondeu.
        Ex: "Grave aí que eu respondi sobre a Constituição."
        """
        msg_obj = {"role": "assistant", "content": message}
        self._persist_message(msg_obj)

    def _persist_message(self, msg_obj):
        """
        Ação interna de 'Escrever no Caderno'.
        É aqui que a gravação acontece de verdade (no Redis ou na RAM).
        """
        if self.use_redis:
            try:
                # Empurra (push) a nova mensagem para o final da lista no Redis
                self.client.rpush(self.session_id, json.dumps(msg_obj))
            except Exception as e:
                print(f"   (Memory) ❌ Erro ao salvar no Redis: {e}")
        else:
            # Adiciona no final da lista da memória RAM
            self.local_history.append(msg_obj)