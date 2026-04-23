#importar bibliotecas necessárias para análise de dados e visualização
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

print(df.shape)
print(df.head())

#Visão geral dos dados
print(df.info())
print("\n--- Estatísticas ---")
print(df.describe())

#Distribuição da variável alvo
contagem = df["Diabetes"].value_counts()
print(contagem)

plt.figure(figsize=(5, 4))
sns.countplot(x="Diabetes", data=df, palette="Set2")
plt.title("Distribuição: tem diabetes vs não tem")
plt.xticks([0, 1], ["Sem diabetes (0)", "Com diabetes (1)"])
plt.show()

#Histogramas de todas as features
df.hist(figsize=(12, 8), bins=20, color="steelblue", edgecolor="white")
plt.suptitle("Distribuição de cada feature", y=1.02)
plt.tight_layout()
plt.show()

#Boxplots por classe de diabetes
fig, axes = plt.subplots(2, 4, figsize=(14, 8))
features = ["Gestações","Glicose","PressãoSanguínea",
            "EspessuraPele","Insulina","IMC",
            "HistóricoFamiliar","Idade"]

for i, col in enumerate(features):
    ax = axes[i // 4][i % 4]
    sns.boxplot(x="Diabetes", y=col, data=df,
                palette=["#5DCAA5","#D85A30"], ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")

plt.suptitle("Features separadas por classe de diabetes")
plt.tight_layout()
plt.show()

#Mapa de correlação
plt.figure(figsize=(10, 8))
corr = df.corr()

sns.heatmap(corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=0.5)

plt.title("Correlação entre as variáveis")
plt.show()

#Pairplot
sns.pairplot(df, hue="Diabetes",
             vars=["Glicose","IMC","Idade","Gestações"],
             palette={0:"#5DCAA5", 1:"#D85A30"},
             plot_kws={"alpha": 0.5})

plt.suptitle("Relação entre as principais features", y=1.02)
plt.show()