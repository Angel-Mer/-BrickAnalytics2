import duckdb
from pathlib import Path

ruta = Path(__file__).resolve().parent

con = duckdb.connect(
    str(ruta / "lego.db"),
    read_only=True
)

print("=" * 65)
print("BRICK ANALYTICS 2.0")
print("UNIDAD 1 - FUNDAMENTOS DEL ANALISIS DE DATOS")
print("=" * 65)

# 1. Situacion de negocio
print("\nSITUACION DE NEGOCIO")
print("Analizar la rentabilidad de los conjuntos LEGO")
print("e identificar patrones en un mercado simulado.")

# 2. Inspeccion de las tablas
print("\nTABLAS DISPONIBLES:")
print(con.execute("SHOW TABLES").df())

# 3. Estructura de los datos
print("\nESTRUCTURA DEL DATASET:")
print(con.execute("DESCRIBE sets_lego").df())

# 4. Exploracion inicial
print("\nPRIMEROS 5 REGISTROS:")
print(con.execute("""
    SELECT *
    FROM sets_lego
    LIMIT 5
""").df().to_string(index=False))

# 5. Consulta analitica con SQL
print("\nRESUMEN GENERAL:")
print(con.execute("""
    SELECT
        COUNT(*) AS registros,
        COUNT(DISTINCT set_id) AS conjuntos,
        COUNT(DISTINCT tematica) AS tematicas,
        ROUND(AVG(precio_original), 2) AS precio_medio,
        ROUND(AVG(rentabilidad), 2) AS rentabilidad_media
    FROM sets_lego
""").df().to_string(index=False))

# 6. Analisis por tematica
print("\nANALISIS POR TEMATICA:")
print(con.execute("""
    SELECT
        tematica,
        COUNT(*) AS observaciones,
        ROUND(AVG(precio_original), 2) AS precio_medio,
        ROUND(AVG(precio_reventa), 2) AS reventa_media,
        ROUND(AVG(rentabilidad), 2) AS rentabilidad_media
    FROM sets_lego
    GROUP BY tematica
    ORDER BY rentabilidad_media DESC
""").df().to_string(index=False))

# 7. Etica y privacidad
print("\nPROTOCOLO ETICO Y PRIVACIDAD:")
print("Los precios y estados son simulados.")
print("No se utilizan datos personales de compradores.")
print("Los resultados tienen fines academicos.")
print("No representan precios reales del mercado.")
print("No garantizan rendimientos futuros.")

con.close()

print("\nUNIDAD 1 FINALIZADA.")