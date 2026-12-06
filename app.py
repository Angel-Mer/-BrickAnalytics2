from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import duckdb
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Brick Analytics 2.0', page_icon='🧱', layout='wide')
st.markdown('''<style>.stApp {background:#111;color:#eee} h1,h2,h3 {color:#FFD500!important} [data-testid="stMetric"] {background:#222;border:1px solid #444;border-radius:12px;padding:16px}</style>''', unsafe_allow_html=True)
@st.cache_data
def load(name):
    return pd.read_csv(ROOT / name)

def chart(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#111111',plot_bgcolor='#171717')
    st.plotly_chart(fig,use_container_width=True)

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)

def money(x): return f'${x:,.2f} MXN'
def pct(x): return f'{x:.2f}%'
def download(df,name):
    st.download_button('Descargar datos CSV',df.to_csv(index=False).encode('utf-8-sig'),name,'text/csv')

raw=load('sets_lego.csv')
clean=load('sets_lego_limpios.csv')
inf=load('sets_lego_inferencial.csv')
seg=load('sets_lego_segmentados.csv')
profiles=load('perfiles_clusters.csv')
evalk=load('evaluacion_kmeans.csv')
features=['precio_original','antiguedad','retirado']
model=sm.OLS(inf['precio_reventa'],sm.add_constant(inf[features],has_constant='add')).fit()
k=seg.cluster.nunique()
colors=['#FFD500','#E31837','#38BDF8','#A78BFA','#22C55E','#FB923C','#EC4899']
seg['segmento']=seg.cluster.astype(str)
st.sidebar.title('🧱 BRICK ANALYTICS 2.0')
page=st.sidebar.radio('Navegación',['Inicio','U1 · Fundamentos','U2 · Estadística descriptiva','U3 · Preparación de datos','U4 · Inferencia','U5 · K-Means','U6 · Dashboard interactivo','Predictor de precios','Calculadora','Acerca del proyecto'])
st.sidebar.divider()
st.sidebar.caption('Ángel Leonardo Mercado Miranda · 23680421')
st.title('🧱 BRICK ANALYTICS 2.0')
st.info('Proyecto académico: precios y estados simulados. No son cotizaciones reales.')
if page=='Inicio':
    st.header('Panel general')
    metrics([('Observaciones',len(raw)),('Sets diferentes',raw.set_id.nunique()),('Rentabilidad media',pct(raw.rentabilidad.mean())),('R² entrenamiento',pct(model.rsquared*100)),('Segmentos',k)])
    a,b=st.columns(2)
    with a: chart(px.bar(raw.groupby('tematica',as_index=False).rentabilidad.mean().sort_values('rentabilidad'),x='rentabilidad',y='tematica',orientation='h',title='Rentabilidad por temática',color_discrete_sequence=['#FFD500']))
    with b: chart(px.pie(raw,names='estado',hole=.55,title='Estado simulado',color_discrete_sequence=colors))
    st.write('Objetivo: explorar el comportamiento de precios y rentabilidad de conjuntos LEGO mediante análisis descriptivo, inferencial y segmentación no supervisada.')
elif page.startswith('U1'):
    st.header('Unidad 1 · Fundamentos del análisis de datos')
    with duckdb.connect(str(ROOT/'lego.db'),read_only=True) as con:
        st.subheader('Tablas disponibles'); st.dataframe(con.execute('SHOW TABLES').df())
        st.subheader('Estructura del dataset'); st.dataframe(con.execute('DESCRIBE sets_lego').df())
        st.code('SELECT tematica, COUNT(*) AS observaciones, AVG(rentabilidad) AS rentabilidad_media FROM sets_lego GROUP BY tematica ORDER BY rentabilidad_media DESC;',language='sql')
        st.dataframe(con.execute('SELECT tematica, COUNT(*) AS observaciones, AVG(rentabilidad) AS rentabilidad_media FROM sets_lego GROUP BY tematica ORDER BY rentabilidad_media DESC').df())
    st.subheader('Catálogo'); st.dataframe(raw,use_container_width=True); download(raw,'catalogo.csv')
    st.write('Privacidad: no se utilizan datos personales de compradores.')
elif page.startswith('U2'):
    st.header('Unidad 2 · Estadística descriptiva y exploratoria')
    cols=['piezas','antiguedad','precio_original','precio_reventa','rentabilidad']
    st.dataframe(raw[cols].describe().T,use_container_width=True)
    v=st.selectbox('Variable',cols,index=4)
    q1,q3=raw[v].quantile([.25,.75]); iqr=q3-q1
    out=raw[(raw[v]<q1-1.5*iqr)|(raw[v]>q3+1.5*iqr)]
    metrics([('Media',f'{raw[v].mean():,.2f}'),('Mediana',f'{raw[v].median():,.2f}'),('Atípicos IQR',len(out))])
    a,b=st.columns(2)
    with a: chart(px.histogram(raw,x=v,nbins=20,color_discrete_sequence=['#E31837']))
    with b: chart(px.box(raw,y=v,color_discrete_sequence=['#FFD500']))
    st.dataframe(out,use_container_width=True)
    st.image(str(ROOT/'graficas/panel_unidad2.png'))
elif page.startswith('U3'):
    st.header('Unidad 3 · Preparación y limpieza')
    metrics([('Filas originales',len(raw)),('Filas finales',len(clean)),('Nulos finales',int(clean.isna().sum().sum())),('Duplicados originales',int(raw.duplicated().sum()))])
    st.write('Codificación del estado, tratamiento IQR mediante capping y transformaciones de escala.')
    st.dataframe(clean[['estado','retirado','precio_original','precio_original_capping','precio_log','precio_minmax','precio_z','antiguedad_z','rentabilidad_z']])
    st.dataframe(clean[['precio_z','antiguedad_z','rentabilidad_z']].agg(['mean','std']))
    chart(px.histogram(clean,x='precio_z',color_discrete_sequence=['#FFD500'],title='Precio estandarizado'))
    download(clean,'datos_limpios.csv')
elif page.startswith('U4'):
    st.header('Unidad 4 · Estadística inferencial')
    metrics([('R²',f'{model.rsquared:.4f}'),('R² ajustado',f'{model.rsquared_adj:.4f}'),('RMSE entrenamiento',money(np.sqrt(np.mean(inf.residuos**2))))])
    chart(px.imshow(inf[['piezas','antiguedad','precio_original','retirado','precio_reventa','rentabilidad']].corr(),text_auto='.2f',zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='Correlación de Pearson'))
    fig=px.scatter(inf,x='precio_predicho',y='precio_reventa',color='tematica',title='Observados frente a predichos'); lo=min(inf.precio_predicho.min(),inf.precio_reventa.min()); hi=max(inf.precio_predicho.max(),inf.precio_reventa.max()); fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash='dash')); chart(fig)
    st.code(model.summary().as_text())
    st.subheader('Prueba de hipótesis de Welch unilateral')
    a=inf.loc[inf.retirado==1,'rentabilidad']; b=inf.loc[inf.retirado==0,'rentabilidad']
    t,p=stats.ttest_ind(a,b,equal_var=False,alternative='greater')
    alpha=st.selectbox('Nivel de significancia',[.01,.05,.10],index=1)
    metrics([('Retirados',pct(a.mean())),('Disponibles',pct(b.mean())),('Valor p',f'{p:.3e}')])
    st.write(f'Estadístico t: {t:.4f}. '+('Se rechaza H0.' if p<alpha else 'No se rechaza H0.'))
    chart(px.box(inf,x='estado',y='rentabilidad',color='estado',color_discrete_sequence=colors))
    st.warning('Resultados sobre datos simulados y métricas de ajuste en entrenamiento. Las observaciones repetidas por set pueden incumplir independencia; la inferencia es ilustrativa.')
    st.image(str(ROOT/'graficas/panel_unidad4.png'))
elif page.startswith('U5'):
    st.header('Unidad 5 · Agrupamiento inteligente K-Means')
    st.write('1. Selección de variables: precio, antigüedad y rentabilidad. 2. Preparación y estandarización. 3. Evaluación de k. 4. Entrenamiento. 5. Perfilado. 6. Visualización e interpretación.')
    metrics([('Segmentos',k),('Silhouette seleccionado',f'{evalk.loc[evalk.k==k,"silhouette"].iloc[0]:.4f}'),('Observaciones',len(seg))])
    a,b=st.columns(2)
    with a: chart(px.line(evalk,x='k',y='inercia',markers=True,title='Método del codo'))
    with b: chart(px.line(evalk,x='k',y='silhouette',markers=True,title='Coeficiente Silhouette'))
    chart(px.scatter(seg,x='PCA1',y='PCA2',color='segmento',hover_data=['nombre','rentabilidad'],color_discrete_sequence=colors,title='Segmentación mediante PCA'))
    st.dataframe(profiles,use_container_width=True)
    chart(px.bar(profiles,x='cluster',y='rentabilidad_promedio',title='Rentabilidad por segmento',color_discrete_sequence=['#FFD500']))
    st.caption('Silhouette cercano a 0.37 indica separación moderada; los grupos no son categorías de inversión garantizadas.')
    download(seg,'segmentacion.csv')
elif page.startswith('U6'):
    st.header('Unidad 6 · Dashboard interactivo')
    a,b,c=st.columns(3)
    themes=a.multiselect('Temáticas',sorted(seg.tematica.unique()),default=sorted(seg.tematica.unique()))
    states=b.multiselect('Estado',sorted(seg.estado.unique()),default=sorted(seg.estado.unique()))
    groups=c.multiselect('Segmentos',sorted(seg.cluster.unique()),default=sorted(seg.cluster.unique()))
    query=st.text_input('Buscar nombre o número de set')
    d=seg[seg.tematica.isin(themes)&seg.estado.isin(states)&seg.cluster.isin(groups)]
    if query: d=d[d.nombre.str.contains(query,case=False,regex=False)|d.set_id.astype(str).str.contains(query,regex=False)]
    if d.empty: st.warning('No hay observaciones para estos filtros.')
    else:
        metrics([('Observaciones',len(d)),('Sets',d.set_id.nunique()),('Rentabilidad media',pct(d.rentabilidad.mean())),('Reventa media',money(d.precio_reventa.mean()))])
        a,b=st.columns(2)
        with a: chart(px.scatter(d,x='precio_original',y='rentabilidad',color='segmento',hover_data=['nombre'],color_discrete_sequence=colors))
        with b: chart(px.histogram(d,y='tematica',color='segmento',color_discrete_sequence=colors,barmode='stack'))
        chart(px.box(d,x='segmento',y='rentabilidad',color='segmento',color_discrete_sequence=colors))
        st.dataframe(d[['set_id','nombre','tematica','estado','precio_original','precio_reventa','rentabilidad','cluster']],use_container_width=True)
        download(d,'catalogo_filtrado.csv')
elif page=='Predictor de precios':
    st.header('Predictor de precios · Modelo OLS')
    price=st.number_input('Precio original (MXN)',min_value=1.,value=5000.)
    age=st.slider('Antigüedad en años',0,12,5)
    retired=st.selectbox('Estado',['Disponible','Retirado'])
    if st.button('Predecir valor de reventa'):
        x=pd.DataFrame([{'const':1.,'precio_original':price,'antiguedad':age,'retirado':int(retired=='Retirado')}])
        pred=float(model.predict(x).iloc[0]); metrics([('Reventa estimada',money(pred)),('Ganancia estimada',money(pred-price)),('Rentabilidad estimada',pct((pred-price)/price*100))])
        if pred<0 or price<inf.precio_original.min() or price>inf.precio_original.max() or age<inf.antiguedad.min() or age>inf.antiguedad.max(): st.warning('Predicción fuera del rango observado o económicamente inválida; interpretar con cautela.')
    st.caption('Modelo académico, no pronóstico validado del mercado real.')
elif page=='Calculadora':
    st.header('Calculadora de rentabilidad')
    buy=st.number_input('Precio de compra',min_value=0.,value=4500.)
    sell=st.number_input('Precio de venta',min_value=0.,value=7200.)
    costs=st.number_input('Gastos adicionales',min_value=0.,value=200.)
    total=buy+costs; profit=sell-total
    metrics([('Inversión total',money(total)),('Ganancia neta',money(profit)),('Rentabilidad',pct(profit/total*100) if total else 'No definida')])
else:
    st.header('Instituto Tecnológico de Cuautla')
    st.write('Alumno: Ángel Leonardo Mercado Miranda · 23680421')
    st.write('Materia: Fundamentos de Análisis de Datos')
    st.write('Docente: Arístides Caballero Alfaro')
    st.write('Proyecto integrador de las unidades 1 a 6.')
    st.write('Tecnologías: Python, DuckDB, Pandas, NumPy, SciPy, Statsmodels, Scikit-learn, Plotly y Streamlit.')
    st.write('Proyecto educativo no afiliado a LEGO.')
