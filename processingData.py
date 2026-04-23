#importar bibliotecas necessárias para análise de dados e visualização
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")

#Carregar o dataset do diabetes
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

colunas = ["Gestações","Glicose","PressãoSanguínea",
           "EspessuraPele","Insulina","IMC",
           "HistóricoFamiliar","Idade","Diabetes"]

df = pd.read_csv(url, names=colunas)

# Colunas onde zero é biologicamente impossível
cols_zero = ["Glicose","PressãoSanguínea",
             "EspessuraPele","Insulina","IMC"]

# Substituir 0 por NaN (dado faltante de verdade)
df[cols_zero] = df[cols_zero].replace(0, np.nan)

print("Valores faltantes por coluna:")
print(df.isnull().sum())


# Inputar com a mediana
imputer = SimpleImputer(strategy="median")

# Separar features da variável alvo
X = df.drop("Diabetes", axis=1)
y = df["Diabetes"]

# Imputar apenas nas features (nunca no y!)
X_imputado = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

print("Zeros restantes após imputação:")
print((X_imputado == 0).sum())

# Treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(
    X_imputado, y,
    test_size=0.2,       # 20% pra teste
    random_state=42,     # reprodutibilidade
    stratify=y           # mantém proporção das classes
)

print(f"Treino: {X_train.shape[0]} amostras")
print(f"Teste:  {X_test.shape[0]} amostras")
print(f"\nClasses no treino: {y_train.value_counts().to_dict()}")
print(f"Classes no teste:  {y_test.value_counts().to_dict()}")


# Normalização das features (StandardScaler)
scaler = StandardScaler()

# Fit APENAS no treino, transform em ambos
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Verificar resultado
train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
print("Média após escalonamento (deve ser ~0):")
print(train_df.mean().round(2))
print("\nDesvio padrão (deve ser ~1):")
print(train_df.std().round(2))


# Checar shapes finais
print("X_train_scaled:", X_train_scaled.shape)
print("X_test_scaled: ", X_test_scaled.shape)
print("y_train:       ", y_train.shape)
print("y_test:        ", y_test.shape)

# Salvar o scaler para usar depois na produção
joblib.dump(scaler, "scaler.pkl")
joblib.dump(imputer, "imputer.pkl")

print("\nScaler e imputer salvos!")