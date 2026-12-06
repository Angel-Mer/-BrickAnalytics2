import duckdb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 3 - PREPARACION Y LIMPIEZA DE DATOS")
print("=" * 65)

# 1. Cargar datos desde DuckDB
con = duckdb.connect("lego.db", read_only=True)
df = con.execute("SELECT * FROM sets_lego").df()
con.close()

print("\nDIMENSIONES ORIGINALES:")
print(df.shape)

# 2. Identificar valores faltantes
print("\nVALORES FALTANTES:")
print(df.isnull().sum())

# 3. Identificar duplicados
print("\nREGISTROS DUPLICADOS:")
print(df.duplicated().sum())

df = df.drop_duplicates().copy()

# 4. Limpieza de variables categoricas
for columna in ["nombre", "tematica", "estado"]:
    df[columna] = df[columna].str.strip()

# 5. Imputacion mediante mediana
variables = [
    "piezas",
    "antiguedad",
    "precio_original",
    "precio_reventa",
    "rentabilidad"
]

for columna in variables:
    df[columna] = pd.to_numeric(
        df[columna], errors="coerce"
    )
    df[columna] = df[columna].fillna(
        df[columna].median()
    )

# 6. Validacion de registros
df = df[
    (df["precio_original"] > 0) &
    (df["precio_reventa"] >= 0) &
    (df["piezas"] > 0) &
    (df["antiguedad"] >= 0) &
    (df["estado"].isin(["Retirado", "Disponible"]))
].copy()

# 7. Codificacion categorica
df["retirado"] = (
    df["estado"] == "Retirado"
).astype(int)

print("\nCODIFICACION DEL ESTADO:")
print(df[["estado", "retirado"]].head(10))

# 8. Deteccion de outliers y capping
print("\nTRATAMIENTO DE VALORES ATIPICOS:")

for columna in variables:
    q1 = df[columna].quantile(0.25)
    q3 = df[columna].quantile(0.75)

    iqr = q3 - q1

    inferior = q1 - 1.5 * iqr
    superior = q3 + 1.5 * iqr

    atipicos = (
        (df[columna] < inferior) |
        (df[columna] > superior)
    ).sum()

    df[columna + "_capping"] = df[columna].clip(
        lower=inferior,
        upper=superior
    )

    print(f"\nVariable: {columna}")
    print(f"Limite inferior: {inferior:.2f}")
    print(f"Limite superior: {superior:.2f}")
    print(f"Valores atipicos: {atipicos}")

# 9. Transformacion logaritmica
df["precio_log"] = np.log1p(
    df["precio_original"]
)

# 10. Normalizacion Min-Max
minmax = MinMaxScaler()

df["precio_minmax"] = minmax.fit_transform(
    df[["precio_log"]]
).ravel()

# 11. Estandarizacion Z-Score
# Variables seleccionadas para K-Means
variables_cluster = [
    "precio_log",
    "antiguedad",
    "rentabilidad"
]

scaler = StandardScaler()

datos_escalados = scaler.fit_transform(
    df[variables_cluster]
)

columnas_normalizadas = [
    "precio_z",
    "antiguedad_z",
    "rentabilidad_z"
]

df[columnas_normalizadas] = datos_escalados

print("\nDATOS NORMALIZADOS:")
print(df[columnas_normalizadas].head(10))

print("\nMEDIA DE VARIABLES ESTANDARIZADAS:")
print(df[columnas_normalizadas].mean().round(6))

print("\nDESVIACION ESTANDAR:")
print(
    df[columnas_normalizadas]
    .std(ddof=0)
    .round(6)
)

# 12. Exportar datos
df.to_csv(
    "sets_lego_limpios.csv",
    index=False
)

df_cluster = df[
    [
        "registro_id",
        "set_id",
        "nombre",
        "tematica",
        "estado"
    ] + columnas_normalizadas
]

df_cluster.to_csv(
    "datos_kmeans.csv",
    index=False
)

print("\nDIMENSIONES FINALES:")
print(df.shape)

print("\nVALORES FALTANTES FINALES:")
print(df.isnull().sum())

print("\nARCHIVOS GENERADOS:")
print("sets_lego_limpios.csv")
print("datos_kmeans.csv")

print("\nUNIDAD 3 FINALIZADA.")