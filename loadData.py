import pandas as pd

# URL do dataset (hospedado no GitHub)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"

# Nomes das colunas (o arquivo não tem cabeçalho)
colunas = [
    "gravidez", "glicose", "pressao", "espessura_pele",
    "insulina", "imc", "historico_familiar", "idade", "diabetes"
]

# Carregar os dados
df = pd.read_csv(url, names=colunas)

# Primeiras inspeções
print(df.shape)       # (768, 9)
print(df.head())
print(df.info())
print(df.describe())