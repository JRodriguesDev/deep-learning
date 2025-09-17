# Classificação de Imagens com Deep Learning | Fashion MNIST

## Descrição do Projeto

Este projeto é uma solução para o desafio de classificação de imagens **Fashion MNIST**, um conjunto de dados amplamente utilizado para introdução ao Deep Learning. O objetivo é treinar uma rede neural para classificar corretamente imagens de 10 categorias de itens de vestuário.

---

### O Desafio

O Fashion MNIST é um substituto mais complexo para o famoso conjunto de dados MNIST de dígitos manuscritos. Ele consiste em 70.000 imagens em tons de cinza (28x28 pixels), cada uma pertencente a uma de 10 classes, como camisetas, calças, tênis, etc. O desafio é construir um modelo que possa identificar e classificar com precisão cada um desses itens.

### Metodologia

A solução utiliza uma **Rede Neural Convolucional (CNN)**, uma arquitetura de Deep Learning que é ideal para o reconhecimento de padrões em dados de imagem. O modelo foi construído e treinado usando a biblioteca **Keras** com **TensorFlow** no backend.

O processo de treinamento inclui:
-   Pré-processamento das imagens.
-   Definição das camadas convolucionais para extrair features.
-   Uso de camadas densas (Fully Connected) para a classificação final.

### Resultados

O modelo alcançou uma precisão de **[Adicionar sua porcentagem de precisão aqui, ex: 90% ou 92.5%]** na classificação das imagens do conjunto de teste, demonstrando a eficácia da arquitetura CNN para essa tarefa.

---

### Tecnologias Utilizadas

-   **Linguagem:** Python
-   **Ambiente:** Jupyter Notebook
-   **Deep Learning Framework:** TensorFlow, Keras
-   **Bibliotecas:** NumPy, Matplotlib, Seaborn
