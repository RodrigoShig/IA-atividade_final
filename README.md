# Análise Preditiva de Hesitação Vacinal (H1N1) com Redes Neurais e XAI

Projeto focado na criação de um modelo preditivo para classificar a probabilidade de adesão à vacina do H1N1. O sistema utiliza uma Rede Neural Artificial (Deep Learning) aliada a técnicas de Inteligência Artificial Explicável (XAI) operando através de uma interface web interativa.

## Contexto e Base de Dados
O modelo foi treinado utilizando o dataset **Flu Shot Learning** (proveniente da plataforma DrivenData), que contém dados reais da *National 2009 H1N1 Flu Survey* dos Estados Unidos. O objetivo principal é prever a variável binária `h1n1_vaccine`, identificando padrões demográficos e comportamentais que levam ao abandono ou hesitação vacinal. Este tipo de análise é fundamental para otimizar a alocação de recursos em campanhas de saúde pública.

## Tecnologias Utilizadas
* **Linguagem:** Python
* **Deep Learning:** TensorFlow / Keras
* **Web Framework:** Flask
* **Explainable AI (XAI):** SHAP (Shapley Additive Explanations)
* **Processamento e Machine Learning:** Pandas, NumPy, Scikit-Learn
* **Visualização:** Matplotlib

## Estrutura do Projeto
A arquitetura do repositório está organizada da seguinte forma:

* `app.py`: Script principal do servidor web, responsável por carregar o modelo em cache, receber os dados do formulário, normalizar as entradas e renderizar o resultado gráfico em tempo real.
* `treinamento.py`: Script utilizado para o pipeline de dados (imputação e codificação) e treinamento da Rede Neural.
* `data/`: Diretório contendo os arquivos originais da pesquisa (`training_set_features.csv` e `training_set_labels.csv`).
* `models/`: Diretório contendo o arquivo `modelo_vacinacao.h5`, que é a rede neural compilada e treinada (Topologia: 32 -> 16 -> 1 neurônios).
* `resultados/`: Contém as evidências estáticas de validação e métricas de erro global do algoritmo (`grafico_treinamento.png` e `matriz_confusao.png`).
* `templates/` e `static/`: Diretórios responsáveis pelo frontend da aplicação (telas HTML e gráficos dinâmicos do SHAP).
* `requirements.txt`: Mapeamento das bibliotecas principais travadas em suas versões exatas e estáveis para replicação de ambiente.

## Como Executar Localmente

1. **Instale as dependências listadas:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Inicie o servidor Flask:**
   ```bash
   python app.py
   ```

3. **Acesse a interface gráfica:**
   Abra o seu navegador padrão e acesse `http://127.0.0.1:5000`

*Importante: Os arquivos CSV de treino originais foram mantidos no repositório de forma intencional. O servidor depende da leitura estatística inicial destes dados para calibrar o método de padronização (`StandardScaler`) no momento do boot.*

## Explicabilidade Dinâmica (SHAP)
O diferencial tecnológico desta aplicação é a sua transparência. Ao invés de entregar uma decisão baseada em uma "caixa preta", o projeto implementa o método SHAP. 

A cada nova submissão de formulário, o backend recalcula matematicamente o peso de cada variável de entrada (como Idade, Escolaridade e Recomendação Médica). O usuário recebe um painel visual justificando de forma exata quais fatores aumentaram ou diminuíram a probabilidade daquele indivíduo se vacinar, de acordo com o aprendizado da rede neural.