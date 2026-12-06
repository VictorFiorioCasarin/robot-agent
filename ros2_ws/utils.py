import re

# Função para limpar output do LLM
def clean_llm_output(text: str) -> str:
    """Remove caracteres unicode inválidos e texto em outros idiomas"""
    # Remove caracteres unicode não-ASCII exceto pontuação comum
    cleaned = re.sub(r'[^\x00-\x7F]+', '', text)
    # Remove tags <unused...>
    cleaned = re.sub(r'<unused\d+>', '', cleaned)
    return cleaned.strip()
