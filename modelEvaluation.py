from sklearn.metrics import (accuracy_score,
                              classification_report)
import joblib
import processingData as pData
import trainData as tData
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, roc_auc_score    
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
import numpy as np

# Carregar melhor modelo (ou usar o da etapa anterior)
modelo = joblib.load("modelo.pkl")
y_pred = modelo.predict(pData.X_test_scaled)

# Acurácia simples
acc = accuracy_score(pData.y_test, y_pred)
print(f"Acurácia: {acc:.2%}\n")

# Relatório completo
print(classification_report(
    pData.y_test, y_pred,
    target_names=["Sem diabetes","Com diabetes"]
))

# Matriz de confusão
cm = confusion_matrix(pData.y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Previsto: não","Previsto: sim"],
            yticklabels=["Real: não","Real: sim"])

plt.title("Matriz de confusão")
plt.ylabel("Valor real")
plt.xlabel("Valor previsto")
plt.tight_layout()
plt.show()

# Extrair os 4 quadrantes
tn, fp, fn, tp = cm.ravel()
print(f"Verdadeiro Negativo (TN): {tn}")
print(f"Falso Positivo     (FP): {fp}")
print(f"Falso Negativo     (FN): {fn}")
print(f"Verdadeiro Positivo(TP): {tp}")


# Probabilidades (não predições binárias)
y_prob = modelo.predict_proba(pData.X_test_scaled)[:, 1]

# Calcular curva ROC
fpr, tpr, thresholds = roc_curve(pData.y_test, y_prob)
auc = roc_auc_score(pData.y_test, y_prob)

# Plotar
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="#378ADD",
         lw=2, label=f"Modelo (AUC = {auc:.3f})")
plt.plot([0,1],[0,1], color="#B4B2A9",
         lw=1, linestyle="--", label="Aleatório (AUC = 0.5)")

plt.fill_between(fpr, tpr, alpha=0.08, color="#378ADD")
plt.xlabel("Taxa de falsos positivos (FPR)")
plt.ylabel("Taxa de verdadeiros positivos (TPR)")
plt.title("Curva ROC")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

print(f"AUC-ROC: {auc:.4f}")


# Comparar modelos por AUC-ROC
modelos_dict = {
    "Regressão Logística": tData.lr,
    "Random Forest": tData.rf,
    "Gradient Boosting": tData.gb
}
cores = ["#5DCAA5", "#378ADD", "#7F77DD"]

plt.figure(figsize=(7, 5))

for (nome, mod), cor in zip(modelos_dict.items(), cores):
    y_prob = mod.predict_proba(pData.X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(pData.y_test, y_prob)
    auc = roc_auc_score(pData.y_test, y_prob)
    plt.plot(fpr, tpr, color=cor, lw=2,
             label=f"{nome} (AUC={auc:.3f})")

plt.plot([0,1],[0,1],"--",color="#B4B2A9",
         lw=1, label="Aleatório")
plt.xlabel("Taxa de falsos positivos (FPR)")
plt.ylabel("Taxa de verdadeiros positivos (TPR)")
plt.title("Comparação ROC — todos os modelos")
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.show()


# Usar o melhor modelo com CV de 5 folds
scores = cross_val_score(
    tData.melhor_modelo,
    pData.X_imputado,   # dados completos (sem split manual)
    pData.y,
    cv=5,
    scoring="roc_auc"
)

print("AUC por fold:")
for i, s in enumerate(scores, 1):
    print(f"  Fold {i}: {s:.4f}")

print(f"\nMédia: {scores.mean():.4f}")
print(f"Desvio padrão: {scores.std():.4f}")
print(f"Intervalo: {scores.mean()-scores.std():.4f}"
      f" a {scores.mean()+scores.std():.4f}")