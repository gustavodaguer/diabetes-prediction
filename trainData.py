import processingData as pData
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

# Criar e treinar o modelo
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(pData.X_train_scaled, pData.y_train)

# Avaliar no conjunto de teste
y_pred_lr = lr.predict(pData.X_test_scaled)
acc_lr = accuracy_score(pData.y_test, y_pred_lr)

print(f"Acurácia — Regressão Logística: {acc_lr:.2%}")


# Criar e treinar
rf = RandomForestClassifier(n_estimators=100,
                            random_state=42)
rf.fit(pData.X_train_scaled, pData.y_train)

# Avaliar
y_pred_rf = rf.predict(pData.X_test_scaled)
acc_rf = accuracy_score(pData.y_test, y_pred_rf)

print(f"Acurácia — Random Forest: {acc_rf:.2%}")

# Bônus: importância das features
importancias = pd.Series(rf.feature_importances_,
                         index=pData.X_train.columns)
print("\nFeatures mais importantes:")
print(importancias.sort_values(ascending=False))


# Criar e treinar
gb = GradientBoostingClassifier(n_estimators=100,
                                learning_rate=0.1,
                                random_state=42)
gb.fit(pData.X_train_scaled, pData.y_train)

# Avaliar
y_pred_gb = gb.predict(pData.X_test_scaled)
acc_gb = accuracy_score(pData.y_test, y_pred_gb)

print(f"Acurácia — Gradient Boosting: {acc_gb:.2%}")


# Reunir resultados
resultados = pd.DataFrame({
    "Modelo": ["Regressão Logística",
               "Random Forest",
               "Gradient Boosting"],
    "Acurácia": [acc_lr, acc_rf, acc_gb]
})

resultados["Acurácia"] = resultados["Acurácia"].map("{:.2%}".format)
resultados = resultados.sort_values("Acurácia", ascending=False)
print(resultados.to_string(index=False))

# Visualizar
import matplotlib.pyplot as plt

modelos = ["Log. Reg.", "Random Forest", "Grad. Boosting"]
acuracias = [acc_lr, acc_rf, acc_gb]

plt.figure(figsize=(7, 4))
bars = plt.bar(modelos, acuracias,
               color=["#5DCAA5","#378ADD","#7F77DD"],
               edgecolor="white", width=0.5)

for bar, acc in zip(bars, acuracias):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() - 0.03,
             f"{acc:.1%}", ha="center",
             color="white", fontweight="bold")

plt.ylim(0.5, 1.0)
plt.title("Comparação de acurácia — Pima Indians")
plt.ylabel("Acurácia")
plt.tight_layout()
plt.show()



# Pegar o modelo com maior acurácia
nomes = ["Regressão Logística", "Random Forest",
         "Gradient Boosting"]
acuracias = [acc_lr, acc_rf, acc_gb]
modelos_lista = [lr, rf, gb]

melhor_idx = int(np.argmax(acuracias))
melhor_modelo = modelos_lista[melhor_idx]

print(f"Melhor modelo: {nomes[melhor_idx]}")
print(f"Acurácia:      {acuracias[melhor_idx]:.2%}")

# Salvar
joblib.dump(melhor_modelo, "modelo.pkl")
print("\nModelo salvo em modelo.pkl")