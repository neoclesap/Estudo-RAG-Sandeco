import redis
import json
from typing import List, Dict, Any, Optional

class Memory:
    # Tempo de expiração padrão: 24 horas (para não encher o banco de lixo eterno)
    DEFAULT_EXPIRATION_SECONDS = 24 * 60 * 60

    def __init__(self, expiration_seconds: int = DEFAULT_EXPIRATION_SECONDS):
        # Conexão com Redis rodando no Docker (localhost:6379)
        try:
            self.redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
            if self.redis_client.ping():
                print("✅ Conectado ao Redis!")
            else:
                print("⚠️ Falha no Ping do Redis.")
        except Exception as e:
            print(f"❌ Erro de conexão Redis: {e}")
            raise e
        
        self.expiration = expiration_seconds

    def _get_key(self, talk_id: str) -> str:
        # Define uma "etiqueta" única para cada conversa no banco
        return f"conversation:{talk_id}"

    def add_memory(self, talk_id: str, role: str, message: str) -> None:
        key = self._get_key(talk_id)
        
        # 1. Recupera o histórico que já existe lá
        existing_history_json = self.redis_client.get(key)
        if existing_history_json:
            history = json.loads(existing_history_json)
        else:
            history = []
        
        # 2. Adiciona a nova mensagem no topo da pilha
        history.insert(0, {"role": role, "content": message})

        # 3. Salva tudo de volta no Redis (com prazo de validade)
        updated_history_json = json.dumps(history)
        self.redis_client.set(key, updated_history_json, ex=self.expiration)

    def get_conversation(self, talk_id: str) -> Optional[List[Dict[str, Any]]]:
        # Busca a conversa completa pelo ID
        key = self._get_key(talk_id)
        history_json = self.redis_client.get(key)
        
        if history_json:
            return json.loads(history_json)
        return None

    def delete_conversation(self, talk_id: str) -> None:
        # Apaga a conversa (útil para o botão de limpar)
        key = self._get_key(talk_id)
        self.redis_client.delete(key)