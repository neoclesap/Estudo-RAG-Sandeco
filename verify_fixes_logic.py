
import sys
import os

# Adiciona o diretório atual ao path
sys.path.append(os.getcwd())

from agentRAG.agentRAGemini import AgentRAGemini
from augmentation import Augmentation
import config

def test_prompt_logic():
    print("🚀 Iniciando Teste Lógico (Sem API)...\n")
    
    # 1. Testar se o Router Template foi atualizado
    print("--- Teste 1: Template do Router ---")
    try:
        agent = AgentRAGemini()
        # Mock do histórico
        history_mock = [{"role": "user", "content": "Teste"}]
        prompt = agent.create_prompt("Minha pergunta", history_mock)
        
        # Verificações
        if "general_knowledge" in prompt:
            print("✅ SUCESSO: O Prompt contém a instrução 'general_knowledge'.")
        else:
            print("❌ FALHA: 'general_knowledge' não encontrado no prompt do Router.")
            
        if "RESOLVA REFERÊNCIAS" in prompt:
            print("✅ SUCESSO: Instruções de Resolução de Referência presentes.")
        else:
            print("❌ FALHA: Instruções de Referência ausentes.")
            
    except Exception as e:
        print(f"❌ Erro ao instanciar Agent: {e}")

    print("\n")

    # 2. Testar se o Augmentation gera o prompt Geral
    print("--- Teste 2: Template Geral (Augmentation) ---")
    try:
        aug = Augmentation(talk_id="test_session")
        # Injetar memória fake (hack para teste, já que augmentation lê do Redis)
        # Vamos apenas testar o método se ele formata a string, assumindo que augmentation.py está correto na leitura
        # Mas o generate_general_prompt lê do self.memory.
        # Vamos mockar o self.memory.get_conversation
        
        class MockMemory:
            def get_conversation(self, tid):
                return [{"role": "user", "content": "Oi"}, {"role": "assistant", "content": "Olá"}]
        
        aug.memory = MockMemory()
        
        general_prompt = aug.generate_general_prompt("Qual o sentido da vida?")
        
        if "Responda à pergunta do usuário com base no seu conhecimento geral" in general_prompt:
             print("✅ SUCESSO: O prompt gerado usa o GENERAL_TEMPLATE.")
        else:
             print("❌ FALHA: O prompt gerado não parece ser o Geral.")
             
        if "User: Oi" in general_prompt:
             print("✅ SUCESSO: O histórico foi injetado no prompt Geral.")
        else:
             print("❌ FALHA: Histórico não encontrado no prompt Geral.")

    except Exception as e:
        print(f"❌ Erro no Augmentation: {e}")

if __name__ == "__main__":
    test_prompt_logic()
