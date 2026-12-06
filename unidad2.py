import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ruta = Path(__file__).resolve().parent
carpeta = ruta / "graficas"
carpeta.mkdir(exist_ok=True)

con = duckdb.connect(
    str(ruta / "lego.db"),
    read_only=True
)

df = con.execute("SELECT * FROM sets_lego").df()

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 2 - ESTADISTICA DESCRIPTIVA Y EXPLORATORIA")
print("=" * 65)

# 1. Medidas de tendencia central y dispersion

variables = [
    "piezas",
    "antiguedad",
    "precio_original",
    "precio_reventa",
    "rentabilidad"
]

resultados = []

for variable in variables:
    datos = df[variable]

    resultados.append({
        "Variable": variable,
        "Media": datos.mean(),
        "Mediana": datos.median(),
        "Moda": ", ".join(map(str, datos.mode().tolist()))
                if datos.value_counts().max() > 1
                else "Sin moda",
        "Minimo": datos.min(),
        "Maximo": datos.max(),
        "Rango": datos.max() - datos.min(),
        "Varianza": datos.var(),
        "Desviacion": datos.std(),
        "Q1": datos.quantile(0.25),
        "Q3": datos.quantile(0.75)
    })

estadisticas = pd.DataFrame(resultados)

print("\nMEDIDAS ESTADISTICAS:")
print(estadisticas.round(2).to_string(index=False))

estadisticas.to_csv(
    ruta / "estadisticas_unidad2.csv",
    index=False
)

# 2. Deteccion de valores atipicos: regla de Tukey

print("\nDETECCION DE ANOMALIAS - METODO IQR")

resumen = []

for variable in variables:

    q1 = df[variable].quantile(0.25)
    q3 = df[variable].quantile(0.75)

    iqr = q3 - q1

    inferior = q1 - 1.5 * iqr
    superior = q3 + 1.5 * iqr

    atipicos = df[
        (df[variable] < inferior) |
        (df[variable] > superior)
    ]

    resumen.append({
        "Variable": variable,
        "IQR": iqr,
        "Limite inferior": inferior,
        "Limite superior": superior,
        "Atipicos": len(atipicos)
    })

    print(f"\nVariable: {variable}")
    print(f"Q1: {q1:.2f}")
    print(f"Q3: {q3:.2f}")
    print(f"IQR: {iqr:.2f}")
    print(f"Limite inferior: {inferior:.2f}")
    print(f"Limite superior: {superior:.2f}")
    print(f"Valores atipicos: {len(atipicos)}")

pd.DataFrame(resumen).to_csv(
    ruta / "anomalias_unidad2.csv",
    index=False
)

# 3. Deteccion mediante Z-score

print("\nDETECCION MEDIANTE Z-SCORE")

for variable in variables:
    desviacion = df[variable].std(ddof=0)

    if desviacion > 0:
        z = (
            df[variable] - df[variable].mean()
        ) / desviacion

        cantidad = (z.abs() > 3).sum()

        print(f"{variable}: {cantidad} valores atipicos")

# 4. Analisis por tematica

print("\nRENTABILIDAD POR TEMATICA")

tematicas = df.groupby("tematica")[
    "rentabilidad"
].agg(["count", "mean", "median", "std"])

print(
    tematicas.sort_values(
        "mean", ascending=False
    ).round(2)
)

# 5. Visualizacion exploratoria

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(2, 3, figsize=(18, 10))

fig.suptitle(
    "BRICK ANALYTICS 2.0 - ANALISIS EXPLORATORIO",
    fontsize=20,
    fontweight="bold",
    color="#D01030"
)

# Histograma
sns.histplot(
    df["rentabilidad"],
    bins=20,
    kde=True,
    color="#D01030",
    ax=ax[0, 0]
)
ax[0, 0].set_title("1. Distribucion de rentabilidad")
ax[0, 0].set_xlabel("Rentabilidad (%)")

# Caja y bigotes
sns.boxplot(
    y=df["precio_reventa"],
    color="#FFD500",
    ax=ax[0, 1]
)
ax[0, 1].set_title("2. Precio de reventa y atipicos")
ax[0, 1].set_ylabel("Precio (MXN)")

# Dispersion
sns.scatterplot(
    data=df,
    x="precio_original",
    y="precio_reventa",
    hue="estado",
    ax=ax[0, 2]
)
ax[0, 2].set_title("3. Precio original vs reventa")

# Rentabilidad por tematica
promedios = df.groupby(
    "tematica"
)["rentabilidad"].mean().sort_values()

colores = [
    "#202020" if tema == "DC" else "#D01030"
    for tema in promedios.index
]

ax[1, 0].barh(
    promedios.index,
    promedios.values,
    color=colores
)
ax[1, 0].set_title("4. Rentabilidad por tematica")
ax[1, 0].set_xlabel("Rentabilidad promedio (%)")

# Comparacion por estado
sns.boxplot(
    data=df,
    x="estado",
    y="rentabilidad",
    color="#FFD500",
    ax=ax[1, 1]
)
ax[1, 1].set_title("5. Rentabilidad por estado")

# Mapa de calor
sns.heatmap(
    df[variables].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=ax[1, 2]
)
ax[1, 2].set_title("6. Matriz de correlacion")

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    carpeta / "panel_unidad2.png",
    dpi=200,
    bbox_inches="tight"
)

con.close()

print("\nARCHIVOS GENERADOS:")
print("estadisticas_unidad2.csv")
print("anomalias_unidad2.csv")
print("graficas/panel_unidad2.png")

print("\nUNIDAD 2 FINALIZADA.")

plt.show()