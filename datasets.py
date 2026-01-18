

class Datasets:
    def __init__(self):
        # Definição dos datasets e suas descrições para o Agente entender
        self.datasets = {
            "synthetic_dataset": "A construção, utilização ou detecção usando datasets sintéticos e artigos científicos",
            "direito_constitucional": "Se a consulta envolver direito, leis, processos, jurisprudência, constituição ou abandono afetivo"
        }

    def get_datasets(self):
        """Retorna o dicionário completo."""
        return self.datasets

    def get_datasets_topics(self):
        """Formata os tópicos em texto para o prompt do Agente."""
        topics = ""
        for dataset, description in self.datasets.items():
            topics += f"- {dataset}: {description}\n"
        return topics