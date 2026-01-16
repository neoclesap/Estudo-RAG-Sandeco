class Chunks:
    # AJUSTE 1: Reduzi o chunk_size padrão de 5000 para 1000 (Melhor para RAG)
    def __init__(self, chunk_size=1000, overlap_size=200):
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        
        # Validação básica
        if self.overlap_size >= self.chunk_size:
            raise ValueError("O tamanho do overlay deve ser menor que o tamanho do chunk")
        if self.chunk_size <= 0 or self.overlap_size < 0:
            raise ValueError("Tamanhos devem ser valores positivos")
    
    def create_chunks(self, text):
        if not text or not isinstance(text, str):
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # Define o final do chunk ideal
            end = min(start + self.chunk_size, text_length)
            
            # Se não é o último chunk, tenta quebrar em uma posição melhor (inteligência)
            if end < text_length:
                chunk_text = text[start:end]
                
                # Procura quebras naturais nos últimos 30% do chunk para não cortar frases no meio
                # Prioridade: 1. Parágrafo (\n\n) -> 2. Frase (. ) -> 3. Espaço ( )
                
                last_paragraph = chunk_text.rfind('\n\n')
                last_sentence = chunk_text.rfind('. ')
                last_space = chunk_text.rfind(' ')

                limit_percent = len(chunk_text) * 0.7
                
                if last_paragraph > limit_percent:
                    end = start + last_paragraph + 2
                elif last_sentence > limit_percent:
                    end = start + last_sentence + 2
                elif last_space > len(chunk_text) * 0.8: # Espaço aceitamos nos últimos 20%
                    end = start + last_space + 1
            
            # Extrai e limpa o chunk
            chunk = text[start:end].strip()
            
            if chunk: 
                chunks.append(chunk)
            
            # AJUSTE DE SEGURANÇA: Avança o cursor
            # O passo deve ser pelo menos 1 para evitar loops infinitos
            step = end - start - self.overlap_size
            if step <= 0:
                step = 1 # Força andar pelo menos 1 caractere se o chunk for minúsculo
                
            # Calcula o próximo start baseando-se no END real encontrado
            # Isso garante que o overlap seja respeitado sobre o que foi cortado
            next_start = end - self.overlap_size
            
            # Se o próximo inicio for menor ou igual ao atual (loop infinito), forçamos o avanço
            if next_start <= start:
                start += step
            else:
                start = next_start

        return chunks
    
    def create_chunks_with_metadata(self, text, source_info=None):
        # Gera os chunks simples
        raw_chunks = self.create_chunks(text)
        
        chunks_with_metadata = []
        current_pos = 0 # Rastreia a posição real no texto original (Estimada)
        
        for i, chunk in enumerate(raw_chunks):
            chunk_len = len(chunk)
            
            chunk_metadata = {
                'chunk_id': i,
                'chunk_text': chunk,
                'chunk_size': chunk_len,
                'total_chunks': len(raw_chunks),
                'chunk_start_char': current_pos, # Posição aproximada
                'source_info': source_info or {}
            }
            chunks_with_metadata.append(chunk_metadata)
            
            # Atualiza a posição para o próximo (considerando que avançamos chunk_len - overlap)
            # Nota: É uma estimativa pois o .strip() removeu espaços
            current_pos += max(0, chunk_len - self.overlap_size)
        
        return chunks_with_metadata
    
    def get_chunk_info(self):
        return {
            'chunk_size': self.chunk_size,
            'overlap_size': self.overlap_size,
            'effective_chunk_step': self.chunk_size - self.overlap_size
        }
    
    def update_settings(self, chunk_size=None, overlap_size=None):
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if overlap_size is not None:
            self.overlap_size = overlap_size
        
        if self.overlap_size >= self.chunk_size:
            raise ValueError("O tamanho do overlay deve ser menor que o tamanho do chunk")