class Augmentation:
    def __init__(self):
        pass

    @staticmethod
    def generate_prompt(query_text, search_results):
        """
        Gera o prompt para o LLM combinando a pergunta e o contexto recuperado.
        Aceita tanto lista de strings quanto lista de dicionários (do novo Retriever).
        """
        
        contexto_formatado = ""
        
        # Itera sobre os resultados para formatar um bloco de texto organizado
        if search_results:
            for i, item in enumerate(search_results):
                # Se for o formato novo (Dicionário com metadados)
                if isinstance(item, dict):
                    texto = item.get('text', '')
                    fonte = item.get('source', 'Desconhecido')
                    contexto_formatado += f"--- TRECHO {i+1} (Fonte: {fonte}) ---\n{texto}\n\n"
                
                # Se for o formato antigo (Apenas String)
                else:
                    contexto_formatado += f"--- TRECHO {i+1} ---\n{item}\n\n"
        else:
            contexto_formatado = "Nenhum contexto relevante encontrado."

        # Monta o Prompt Final
        prompt = f"""
Você é um assistente de IA especializado. Sua tarefa é responder à pergunta do usuário com base EXCLUSIVAMENTE no contexto fornecido abaixo.

<instrucoes>
1. Responda em português do Brasil (pt-br).
2. Use formatação Markdown (negrito, listas) para facilitar a leitura.
3. Cite a fonte da informação (Ex: "Segundo o documento X...") sempre que possível.
4. Se a resposta não estiver no contexto, diga estritamente: "Desculpe, não encontrei essa informação nos documentos fornecidos." Não invente nada.
</instrucoes>

<contexto>
{contexto_formatado}
</contexto>

<pergunta>
{query_text}
</pergunta>
"""
        return prompt