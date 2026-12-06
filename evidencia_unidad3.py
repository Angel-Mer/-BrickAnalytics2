import duckdb
import pandas as pd
import numpy as np

con = duckdb.connect("lego.db", read_only=True)
df = con.execute("SELECT * FROM sets_lego").df()
con.close()

# Copia para una prueba controlada
prueba = df.copy()

# Introducir tres valores faltantes intencionalmente
indices = prueba.index[:3]

originales = prueba.loc[indices, "precio_original"].copy()

prueba.loc[indices, "precio_original"] = np.nan

print("=" * 60)
print("BRICK ANALYTICS 2.0 - EVIDENCIA UNIDAD 3")
print("=" * 60)

print("\nANTES DE LA IMPUTACION:")
print("Valores faltantes:",
      prueba["precio_original"].isna().sum())

# Calcular mediana e imputar
mediana = prueba["precio_original"].median()

prueba["precio_original"] = (
    prueba["precio_original"].fillna(mediana)
)

print("\nDESPUES DE LA IMPUTACION:")
print("Mediana utilizada:", mediana)
print("Valores faltantes:",
      prueba["precio_original"].isna().sum())

# Comparacion de registros
comparacion = pd.DataFrame({
    "Precio original": originales,
    "Antes de imputar": np.nan,
    "Despues de imputar":
        prueba.loc[indices, "precio_original"]
})

print("\nCOMPARACION:")
print(comparacion.to_string())

comparacion.to_csv(
    "evidencia_imputacion.csv",
    index=False
)

# Comparacion del capping
limpios = pd.read_csv("sets_lego_limpios.csv")

variables = [
    "piezas",
    "antiguedad",
    "precio_original",
    "precio_reventa",
    "rentabilidad"
]

resultados = []

for variable in variables:
    antes = limpios[variable]
    despues = limpios[variable + "_capping"]

    resultados.append({
        "Variable": variable,
        "Minimo antes": antes.min(),
        "Minimo despues": despues.min(),
        "Maximo antes": antes.max(),
        "Maximo despues": despues.max(),
        "Media antes": antes.mean(),
        "Media despues": despues.mean(),
        "Registros modificados":
            (antes != despues).sum()
    })

tabla = pd.DataFrame(resultados)

print("\nCOMPARACION DEL CAPPING:")
print(tabla.round(2).to_string(index=False))

tabla.to_csv(
    "comparacion_limpieza.csv",
    index=False
)

print("\nPrueba finalizada correctamente.")
print("La base de datos original no fue modificada.")