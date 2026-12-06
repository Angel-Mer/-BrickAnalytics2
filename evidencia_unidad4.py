
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
import matplotlib.pyplot as plt
import os

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 4 - REGRESION LINEAL SIMPLE")
print("=" * 65)

# 1. Cargar datos
df = pd.read_csv("sets_lego_limpios.csv")

# 2. Variables del modelo
x = df["precio_original"]
y = df["precio_reventa"]

# 3. Correlacion de Pearson
r, p_pearson = stats.pearsonr(x, y)

print("\nCORRELACION DE PEARSON:")
print(f"Coeficiente r: {r:.6f}")
print(f"Valor p: {p_pearson:.6e}")

# 4. Regresion lineal simple
X = sm.add_constant(x)
modelo = sm.OLS(y, X).fit()

predicciones = modelo.predict(X)
residuos = modelo.resid

b0 = modelo.params["const"]
b1 = modelo.params["precio_original"]

rmse = np.sqrt(np.mean(residuos ** 2))

print("\nECUACION DE REGRESION:")
print(f"Precio reventa = {b0:.4f} + {b1:.4f} * Precio original")

print("\nMETRICAS:")
print(f"R2: {modelo.rsquared:.6f}")
print(f"RMSE: ${rmse:.2f} MXN")
print(f"Valor p pendiente: {modelo.pvalues['precio_original']:.6e}")

print("\nRESUMEN ESTADISTICO:")
print(modelo.summary())

# 5. Verificacion de normalidad
w, p_shapiro = stats.shapiro(residuos)

print("\nPRUEBA DE SHAPIRO-WILK:")
print(f"W: {w:.6f}")
print(f"Valor p: {p_shapiro:.6e}")

if p_shapiro < 0.05:
    print("Se rechaza la normalidad de los residuos.")
else:
    print("No se rechaza la normalidad de los residuos.")

# 6. Verificacion de homocedasticidad
lm, p_bp, f_stat, p_f = het_breuschpagan(
    residuos, X
)

print("\nPRUEBA DE BREUSCH-PAGAN:")
print(f"Valor p: {p_bp:.6e}")

if p_bp < 0.05:
    print("Existe evidencia de heterocedasticidad.")
else:
    print("No se detecta evidencia de heterocedasticidad.")

# 7. Intervalo de confianza de la diferencia
retirados = df.loc[
    df["estado"] == "Retirado", "rentabilidad"
]

disponibles = df.loc[
    df["estado"] == "Disponible", "rentabilidad"
]

n1 = len(retirados)
n2 = len(disponibles)

v1 = retirados.var(ddof=1) / n1
v2 = disponibles.var(ddof=1) / n2

diferencia = retirados.mean() - disponibles.mean()
error = np.sqrt(v1 + v2)

gl = (v1 + v2)**2 / (
    v1**2 / (n1 - 1) +
    v2**2 / (n2 - 1)
)

critico = stats.t.ppf(0.975, gl)

inferior = diferencia - critico * error
superior = diferencia + critico * error

print("\nINTERVALO DE CONFIANZA AL 95%:")
print(f"Diferencia de medias: {diferencia:.2f} pp")
print(f"IC 95%: [{inferior:.2f}, {superior:.2f}] pp")

# 8. Graficas
os.makedirs("graficas", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

fig.suptitle(
    "BRICK ANALYTICS 2.0 - REGRESION SIMPLE",
    fontsize=18,
    fontweight="bold"
)

orden = np.argsort(x.to_numpy())

axes[0, 0].scatter(
    x, y, color="#D4AC0D", alpha=0.6
)

axes[0, 0].plot(
    x.iloc[orden],
    predicciones.iloc[orden],
    color="#CC0033"
)

axes[0, 0].set_title(
    f"Regresion simple - R2={modelo.rsquared:.2%}"
)

axes[0, 0].set_xlabel("Precio original (MXN)")
axes[0, 0].set_ylabel("Precio reventa (MXN)")

axes[0, 1].scatter(
    predicciones, residuos,
    color="#CC0033", alpha=0.6
)

axes[0, 1].axhline(0, linestyle="--")
axes[0, 1].set_title("Residuos vs valores ajustados")
axes[0, 1].set_xlabel("Precio predicho")
axes[0, 1].set_ylabel("Residuos")

stats.probplot(
    residuos, dist="norm", plot=axes[1, 0]
)

axes[1, 0].set_title("Grafico Q-Q")

axes[1, 1].hist(
    residuos, bins=15,
    color="#D4AC0D", edgecolor="black"
)

axes[1, 1].set_title("Distribucion de residuos")

plt.tight_layout()

plt.savefig(
    "graficas/regresion_simple.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# 9. Exportar resultados
resultados = pd.DataFrame([{
    "intercepto": b0,
    "pendiente": b1,
    "pearson": r,
    "r2": modelo.rsquared,
    "rmse": rmse,
    "p_pearson": p_pearson,
    "p_pendiente": modelo.pvalues["precio_original"],
    "p_shapiro": p_shapiro,
    "p_breusch_pagan": p_bp,
    "diferencia_medias": diferencia,
    "ic95_inferior": inferior,
    "ic95_superior": superior
}])

resultados.to_csv(
    "regresion_simple.csv", index=False
)

with open(
    "modelo_simple.txt", "w", encoding="utf-8"
) as archivo:
    archivo.write(modelo.summary().as_text())

print("\nARCHIVOS GENERADOS:")
print("regresion_simple.csv")
print("modelo_simple.txt")
print("graficas/regresion_simple.png")

print("\nNOTA: Datos simulados.")
print("Metricas calculadas sobre entrenamiento.")
print("Correlacion no implica causalidad.")
print("Las observaciones repetidas por set pueden")
print("limitar el supuesto de independencia.")
print("\nEVIDENCIA UNIDAD 4 FINALIZADA.")
