import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 4 - ANALISIS ESTADISTICO INFERENCIAL")
print("=" * 65)

# 1. Carga de datos procesados
df = pd.read_csv("sets_lego_limpios.csv")

# 2. Correlacion de Pearson
variables = [
    "piezas",
    "antiguedad",
    "precio_original",
    "retirado",
    "precio_reventa",
    "rentabilidad"
]

correlacion = df[variables].corr()

print("\nMATRIZ DE CORRELACION DE PEARSON:")
print(correlacion.round(4))

# 3. Regresion lineal multiple
X = df[
    ["precio_original", "antiguedad", "retirado"]
]

X = sm.add_constant(X)
y = df["precio_reventa"]

modelo = sm.OLS(y, X).fit()

df["precio_predicho"] = modelo.predict(X)
df["residuos"] = y - df["precio_predicho"]

print("\nRESULTADOS DEL MODELO OLS:")
print(modelo.summary())

# 4. Metricas de rendimiento
rmse = np.sqrt(
    np.mean(df["residuos"] ** 2)
)

print("\nMETRICAS DEL MODELO:")
print(f"R2: {modelo.rsquared:.4f}")
print(f"R2 ajustado: {modelo.rsquared_adj:.4f}")
print(f"RMSE: ${rmse:.2f} MXN")

print("\nECUACION DEL MODELO:")

for variable, coeficiente in modelo.params.items():
    print(f"{variable}: {coeficiente:.4f}")

# 5. Diagnostico de residuos
w, p_shapiro = stats.shapiro(df["residuos"])
dw = durbin_watson(df["residuos"])

print("\nPRUEBA DE SHAPIRO-WILK:")
print(f"Estadistico W: {w:.4f}")
print(f"Valor p: {p_shapiro:.6f}")

if p_shapiro < 0.05:
    print("Se rechaza la normalidad de los residuos.")
else:
    print("No se rechaza la normalidad.")

print("\nPRUEBA DE DURBIN-WATSON:")
print(f"Estadistico DW: {dw:.4f}")

# 6. Prueba de hipotesis
retirados = df.loc[
    df["estado"] == "Retirado",
    "rentabilidad"
]

disponibles = df.loc[
    df["estado"] == "Disponible",
    "rentabilidad"
]

print("\nPRUEBA DE HIPOTESIS:")
print("H0: Los sets retirados no tienen mayor rentabilidad.")
print("H1: Los sets retirados tienen mayor rentabilidad.")

t_stat, p_valor = stats.ttest_ind(
    retirados,
    disponibles,
    equal_var=False,
    alternative="greater"
)

print(f"Observaciones retiradas: {len(retirados)}")
print(f"Observaciones disponibles: {len(disponibles)}")

print(f"Media retirados: {retirados.mean():.2f}%")
print(f"Media disponibles: {disponibles.mean():.2f}%")

print(f"Estadistico t: {t_stat:.4f}")
print(f"Valor p: {p_valor:.6e}")

if p_valor < 0.05:
    print("Se rechaza H0 en la simulacion.")
else:
    print("No se rechaza H0.")

# 7. Intervalos de confianza
print("\nINTERVALOS DE CONFIANZA AL 95%:")

for nombre, grupo in [
    ("Retirados", retirados),
    ("Disponibles", disponibles)
]:
    inferior, superior = stats.t.interval(
        0.95,
        df=len(grupo) - 1,
        loc=grupo.mean(),
        scale=stats.sem(grupo)
    )

    print(
        f"{nombre}: "
        f"[{inferior:.2f}%, {superior:.2f}%]"
    )

diferencia = retirados.mean() - disponibles.mean()

print(
    f"\nDiferencia de rentabilidad: "
    f"{diferencia:.2f} puntos porcentuales"
)

# 8. Dashboard estadistico
os.makedirs("graficas", exist_ok=True)

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11),
    constrained_layout=True
)

fig.suptitle(
    "BRICK ANALYTICS 2.0 - ANALISIS INFERENCIAL",
    fontsize=22,
    fontweight="bold",
    color="#CC0033"
)

# Grafica 1: Correlacion
sns.heatmap(
    correlacion,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=axes[0, 0]
)

axes[0, 0].set_title("1. Correlacion de Pearson")

# Grafica 2: Regresion
sns.regplot(
    data=df,
    x="precio_original",
    y="precio_reventa",
    color="#CC0033",
    ax=axes[0, 1]
)

axes[0, 1].set_title("2. Precio original vs Reventa")

# Grafica 3: Observados vs predichos
axes[0, 2].scatter(
    df["precio_predicho"],
    df["precio_reventa"],
    color="#D4AC0D",
    alpha=0.7
)

limite_min = min(
    df["precio_predicho"].min(),
    df["precio_reventa"].min()
)

limite_max = max(
    df["precio_predicho"].max(),
    df["precio_reventa"].max()
)

axes[0, 2].plot(
    [limite_min, limite_max],
    [limite_min, limite_max],
    "r--"
)

axes[0, 2].set_title(
    f"3. Observados vs Predichos R2={modelo.rsquared:.2%}"
)

axes[0, 2].set_xlabel("Precio predicho")
axes[0, 2].set_ylabel("Precio observado")

# Grafica 4: Residuos
axes[1, 0].scatter(
    df["precio_predicho"],
    df["residuos"],
    color="#7D3C98",
    alpha=0.7
)

axes[1, 0].axhline(
    0,
    color="red",
    linestyle="--"
)

axes[1, 0].set_title("4. Residuos vs Ajustados")
axes[1, 0].set_xlabel("Precio predicho")
axes[1, 0].set_ylabel("Residuos")

# Grafica 5: Normalidad
stats.probplot(
    df["residuos"],
    dist="norm",
    plot=axes[1, 1]
)

axes[1, 1].set_title("5. Grafico Q-Q de residuos")

# Grafica 6: Prueba de hipotesis
sns.boxplot(
    data=df,
    x="estado",
    y="rentabilidad",
    color="#F1C40F",
    ax=axes[1, 2]
)

axes[1, 2].set_title("6. Rentabilidad por estado")

# 9. Exportacion
df.to_csv(
    "sets_lego_inferencial.csv",
    index=False
)

correlacion.to_csv(
    "correlacion_unidad4.csv"
)

modelo.params.to_csv(
    "coeficientes_unidad4.csv"
)

with open(
    "modelo_unidad4.txt",
    "w",
    encoding="utf-8"
) as archivo:
    archivo.write(modelo.summary().as_text())

plt.savefig(
    "graficas/panel_unidad4.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nARCHIVOS GENERADOS:")
print("sets_lego_inferencial.csv")
print("correlacion_unidad4.csv")
print("coeficientes_unidad4.csv")
print("modelo_unidad4.txt")
print("graficas/panel_unidad4.png")

print("\nNOTA: Resultados obtenidos con datos simulados.")
print("Las metricas corresponden al ajuste de entrenamiento.")
print("UNIDAD 4 FINALIZADA.")

plt.show()