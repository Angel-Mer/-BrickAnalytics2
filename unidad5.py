
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 5 - AGRUPAMIENTO INTELIGENTE K-MEANS")
print("=" * 65)

os.makedirs("graficas", exist_ok=True)

# PASO 1. Seleccion de variables
df = pd.read_csv("sets_lego_limpios.csv")

variables = [
    "precio_z",
    "antiguedad_z",
    "rentabilidad_z"
]

X = df[variables]

print("\nPASO 1. VARIABLES SELECCIONADAS")
print(X.head())

# PASO 2. Validacion de datos estandarizados
print("\nPASO 2. PREPARACION DE DATOS")
print("Dimensiones:", X.shape)
print("Valores faltantes:")
print(X.isnull().sum())

print("\nMedias:")
print(X.mean().round(4))

# PASO 3. Metodo del codo y Silhouette
inercias = []
silhouettes = []

valores_k = range(2, 11)

for k in valores_k:
    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    etiquetas = modelo.fit_predict(X)

    inercias.append(modelo.inertia_)
    silhouettes.append(
        silhouette_score(X, etiquetas)
    )

evaluacion = pd.DataFrame({
    "k": list(valores_k),
    "inercia": inercias,
    "silhouette": silhouettes
})

print("\nPASO 3. EVALUACION DE CLUSTERS")
print(evaluacion.round(4).to_string(index=False))

k_optimo = int(
    evaluacion.loc[
        evaluacion["silhouette"].idxmax(), "k"
    ]
)

print("\nNumero de clusters seleccionado:", k_optimo)

# PASO 4. Entrenamiento K-Means
modelo_final = KMeans(
    n_clusters=k_optimo,
    random_state=42,
    n_init=10
)

df["cluster"] = modelo_final.fit_predict(X)

print("\nPASO 4. MODELO ENTRENADO")
print(df["cluster"].value_counts().sort_index())

# PASO 5. Caracterizacion de segmentos
perfiles = df.groupby("cluster").agg(
    observaciones=("registro_id", "count"),
    precio_promedio=("precio_original", "mean"),
    reventa_promedio=("precio_reventa", "mean"),
    antiguedad_promedio=("antiguedad", "mean"),
    rentabilidad_promedio=("rentabilidad", "mean")
).round(2)

print("\nPASO 5. PERFIL DE LOS SEGMENTOS")
print(perfiles.to_string())

print("\nDISTRIBUCION POR TEMATICA")
print(pd.crosstab(df["tematica"], df["cluster"]))

print("\nSEGMENTACION DE CONJUNTOS DC")
print(
    df[df["tematica"] == "DC"]
    .groupby("cluster")["rentabilidad"]
    .agg(["count", "mean"])
    .round(2)
)

# Reduccion dimensional para visualizacion
pca = PCA(n_components=2)
componentes = pca.fit_transform(X)

df["PCA1"] = componentes[:, 0]
df["PCA2"] = componentes[:, 1]

# PASO 6. Dashboard
sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(2, 3, figsize=(19, 11))

fig.suptitle(
    "BRICK ANALYTICS 2.0 - SEGMENTACION K-MEANS",
    fontsize=23,
    fontweight="bold",
    color="#CC0033"
)

# Grafica 1. Metodo del codo
ax[0, 0].plot(
    list(valores_k), inercias,
    marker="o", color="#CC0033"
)
ax[0, 0].set_title("1. Metodo del codo")
ax[0, 0].set_xlabel("Numero de clusters")
ax[0, 0].set_ylabel("Inercia")

# Grafica 2. Silhouette
ax[0, 1].plot(
    list(valores_k), silhouettes,
    marker="o", color="#DAA520"
)
ax[0, 1].axvline(
    k_optimo, linestyle="--", color="red"
)
ax[0, 1].set_title("2. Coeficiente Silhouette")
ax[0, 1].set_xlabel("Numero de clusters")
ax[0, 1].set_ylabel("Silhouette")

# Grafica 3. Segmentacion PCA
sns.scatterplot(
    data=df,
    x="PCA1",
    y="PCA2",
    hue="cluster",
    palette="tab10",
    s=65,
    ax=ax[0, 2]
)
ax[0, 2].set_title("3. Segmentacion mediante PCA")

# Grafica 4. Precio y rentabilidad
sns.scatterplot(
    data=df,
    x="precio_original",
    y="rentabilidad",
    hue="cluster",
    palette="tab10",
    ax=ax[1, 0]
)
ax[1, 0].set_title("4. Precio vs rentabilidad")

# Grafica 5. Rentabilidad por cluster
sns.barplot(
    x=perfiles.index,
    y=perfiles["rentabilidad_promedio"],
    color="#E6B800",
    ax=ax[1, 1]
)
ax[1, 1].set_title("5. Rentabilidad por cluster")
ax[1, 1].set_ylabel("Rentabilidad promedio (%)")

# Grafica 6. Tematicas por cluster
pd.crosstab(
    df["tematica"], df["cluster"]
).plot(
    kind="barh",
    stacked=True,
    colormap="tab10",
    ax=ax[1, 2]
)
ax[1, 2].set_title("6. Tematicas por segmento")

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    "graficas/panel_unidad5.png",
    dpi=200,
    bbox_inches="tight"
)

# Exportacion de resultados
df.to_csv("sets_lego_segmentados.csv", index=False)
perfiles.to_csv("perfiles_clusters.csv")
evaluacion.to_csv("evaluacion_kmeans.csv", index=False)

print("\nARCHIVOS GENERADOS:")
print("sets_lego_segmentados.csv")
print("perfiles_clusters.csv")
print("evaluacion_kmeans.csv")
print("graficas/panel_unidad5.png")

print("\nNOTA: Segmentacion basada en datos simulados.")
print("\nUNIDAD 5 FINALIZADA.")

plt.show()
