Este é um projeto em desenvolvimento contínuo de um Módulo de Processamento de Linguagem Natural para Robôs da Categoria RoboCup@Home

# Capacidades do Módulo
Na versão atual, o módulo consegue executar as seguintes ações:
* Conversa natural contextualizada no ambiente da Competição RoboCup@Home, com persona de Robô que ajuda com tarefas domésticas
* Comandos aceitos: entrega de objetos (delivery) e procura de pessoas (find)

# Principais tecnologias utilizadas
* Gemma3:4b (local, via Ollama)
* nomic-embed-text (local, via Ollama)
* Retrieval-Augmented Generation (RAG)
* Langchain
* Robot Operating System (ROS 2 Humble)

# Fluxo do código

## Router
Analise a sentença do usuário, buscando entender se sua intenção é uma conversa com o robô ou que execute algum comando.

## Conversa Natural
Conversa natural contextualizada.

## Comandos
1. Classifica a sentença do usuário, atribuindo tags a palavras.
2. Faz a busca por mais contexto, caso necessário
3. Executa o comando entendido
4. Publica nos tópicos correspondentes do ROS2

# Projeto Legacy
Obs.: Se estiver procurando o projeto original citado no artigo "Desenvolvimento de um Módulo de Processamento de Linguagem Natural para Robôs da Categoria RoboCup@Home", assim como o datasets usados para testes do modelo, acesse: https://github.com/VictorFiorioCasarin/robot-agent-legacy

