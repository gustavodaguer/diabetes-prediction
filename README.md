# 🩺 Predição de Diabetes com Machine Learning

Projeto de classificação binária para prever risco de diabetes usando o dataset Pima Indians. Cobre todo o pipeline de um projeto real de Data Science: da exploração dos dados até a avaliação e salvamento do modelo.

---

## 📊 Resultados

| Modelo | Acurácia | AUC-ROC |
|---|---|---|
| Regressão Logística | ~78% | ~0.83 |
| Random Forest | ~77% | ~0.84 |
| Gradient Boosting | ~80% | ~0.85 |

> **Melhor modelo:** Gradient Boosting com AUC médio de **0.83** em validação cruzada de 5 folds.

---

## 🗂️ Estrutura do projeto

```
diabetes-prediction/
│
├── notebook.ipynb        # Notebook principal com todo o pipeline
├── scaler.pkl            # StandardScaler treinado
├── imputer.pkl           # SimpleImputer treinado
├── modelo.pkl            # Melhor modelo salvo
├── requirements.txt      # Dependências do projeto
└── README.md
```

---

## 🔄 Pipeline

```
Dados brutos
    ↓
Exploração (EDA) — histogramas, correlações, boxplots
    ↓
Pré-processamento — imputação de zeros impossíveis, normalização
    ↓
Treino — Regressão Logística, Random Forest, Gradient Boosting
    ↓
Avaliação — acurácia, matriz de confusão, curva ROC, cross-validation
    ↓
Modelo salvo (modelo.pkl)
```

---

## 📁 Dataset

**Pima Indians Diabetes Database**

- 768 pacientes do sexo feminino com herança indígena Pima
- 8 features clínicas + 1 variável alvo binária
- Fonte: [UCI Machine Learning Repository](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)

| Feature | Descrição |
|---|---|
| Gestações | Número de gestações |
| Glicose | Concentração de glicose no plasma (mg/dL) |
| PressãoSanguínea | Pressão diastólica (mm Hg) |
| EspessuraPele | Espessura da dobra cutânea triciptal (mm) |
| Insulina | Insulina sérica de 2 horas (mu U/ml) |
| IMC | Índice de massa corporal (kg/m²) |
| HistóricoFamiliar | Função de pedigree de diabetes |
| Idade | Idade em anos |
| **Diabetes** | **0 = não tem, 1 = tem** |

---

## 🔍 Principais descobertas da EDA

- **Distribuição das classes:** 65% sem diabetes, 35% com diabetes — levemente desbalanceado
- **Zeros impossíveis:** Insulina (49%), EspessuraPele (30%), Glicose e IMC possuem zeros biologicamente inválidos — tratados como dados faltantes e imputados pela mediana
- **Features mais relevantes:** Glicose e IMC apresentam maior correlação com o diagnóstico (r=0.47 e r=0.29) e maior importância no Random Forest
- **Multicolinearidade:** IMC e EspessuraPele são altamente correlacionados (r=0.64) — esperado do ponto de vista clínico

---

## ⚙️ Decisões técnicas

**Imputação pela mediana** — escolhida por ser resistente a outliers. Insulina e Gestações têm distribuição assimétrica (skewed right), onde a média seria distorcida por valores extremos.

**StandardScaler** — aplicado após o split treino/teste para evitar data leakage. O scaler aprende parâmetros apenas com os dados de treino.

**Stratify no split** — garante que a proporção 65/35 das classes se mantém em ambos os conjuntos, evitando bias na avaliação.

**AUC-ROC como métrica principal** — mais adequada que acurácia para datasets desbalanceados e para o contexto médico, onde a capacidade de separar as classes importa mais que o número bruto de acertos.

---

## 🚀 Como reproduzir

### 1. Clonar o repositório

```bash
git clone https://github.com/seu-usuario/diabetes-prediction.git
cd diabetes-prediction
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Executar o notebook

```bash
jupyter notebook notebook.ipynb
```

Ou abrir direto no Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/seu-usuario/diabetes-prediction/blob/main/notebook.ipynb)

---

## 📦 Usar o modelo salvo

```python
import joblib
import numpy as np

# Carregar artefatos
imputer = joblib.load("imputer.pkl")
scaler  = joblib.load("scaler.pkl")
modelo  = joblib.load("modelo.pkl")

# Exemplo: paciente com 6 gestações, glicose 148, IMC 33.6...
paciente = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])

# Pipeline de inferência
paciente_imputado = imputer.transform(paciente)
paciente_escalado = scaler.transform(paciente_imputado)
risco = modelo.predict_proba(paciente_escalado)[0][1]

print(f"Risco de diabetes: {risco*100:.1f}%")
```

---

## 🛠️ Tecnologias

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=flat&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green?style=flat&logo=pandas)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12+-teal?style=flat)

- **Python 3.10+**
- **pandas** — manipulação de dados
- **numpy** — operações numéricas
- **matplotlib / seaborn** — visualizações
- **scikit-learn** — modelos, métricas e pré-processamento
- **joblib** — serialização de modelos

---

## 📋 requirements.txt

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
joblib>=1.3
jupyter>=1.0
```

---

## 📌 Próximos passos

- [ ] Testar XGBoost e LightGBM
- [ ] Otimizar hiperparâmetros com GridSearchCV
- [ ] Ajustar threshold de decisão para minimizar falsos negativos
- [ ] Criar API de inferência com FastAPI
- [ ] Deploy no Hugging Face Spaces ou Render

---

## 👤 Autor

Feito como projeto prático durante estudos de Data Science e Machine Learning.

Aberto a feedback, sugestões e contribuições!
