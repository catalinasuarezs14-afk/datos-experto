import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="EDA | Educación superior en Colombia",
    page_icon="🎓",
    layout="wide"
)

@st.cache_data
def generar_datos(n=100, seed=42):
    rng = np.random.default_rng(seed)

    departamentos = [
        "Antioquia", "Atlántico", "Bogotá D.C.", "Bolívar", "Boyacá",
        "Caldas", "Cauca", "Cundinamarca", "Nariño", "Santander",
        "Tolima", "Valle del Cauca"
    ]
    sectores = ["Oficial", "Privado"]
    niveles = ["Universitaria", "Tecnológica", "Técnica profesional"]

    df = pd.DataFrame({
        "Departamento": rng.choice(departamentos, size=n),
        "Sector": rng.choice(sectores, size=n, p=[0.42, 0.58]),
        "Nivel de formación": rng.choice(niveles, size=n, p=[0.62, 0.25, 0.13]),
        "Matrícula": rng.integers(300, 25001, size=n),
        "Tasa de deserción (%)": np.round(rng.uniform(4, 18, size=n), 1)
    })

    # Ajustes sencillos para dar mayor coherencia a los datos simulados.
    df.loc[df["Nivel de formación"] == "Técnica profesional", "Matrícula"] = rng.integers(
        300, 7001, size=(df["Nivel de formación"] == "Técnica profesional").sum()
    )
    df.loc[df["Nivel de formación"] == "Tecnológica", "Matrícula"] = rng.integers(
        500, 12001, size=(df["Nivel de formación"] == "Tecnológica").sum()
    )
    return df

st.title("🎓 Educación superior en Colombia")
st.subheader("Exploración y análisis de datos (EDA)")
st.caption(
    "Dashboard demostrativo con datos aleatorios y simulados. "
    "No representa cifras oficiales ni instituciones reales."
)

df = generar_datos()

with st.sidebar:
    st.header("Filtros")
    departamentos_sel = st.multiselect(
        "Departamento",
        options=sorted(df["Departamento"].unique()),
        default=sorted(df["Departamento"].unique())
    )
    sectores_sel = st.multiselect(
        "Sector",
        options=sorted(df["Sector"].unique()),
        default=sorted(df["Sector"].unique())
    )
    niveles_sel = st.multiselect(
        "Nivel de formación",
        options=sorted(df["Nivel de formación"].unique()),
        default=sorted(df["Nivel de formación"].unique())
    )

    st.divider()
    st.caption("El conjunto de datos contiene 100 registros y 5 variables.")

filtrado = df[
    df["Departamento"].isin(departamentos_sel)
    & df["Sector"].isin(sectores_sel)
    & df["Nivel de formación"].isin(niveles_sel)
]

if filtrado.empty:
    st.warning("No hay registros para los filtros seleccionados.")
    st.stop()

# Indicadores principales
c1, c2, c3, c4 = st.columns(4)
c1.metric("Registros", f"{len(filtrado):,}")
c2.metric("Matrícula promedio", f"{filtrado['Matrícula'].mean():,.0f}")
c3.metric("Matrícula total", f"{filtrado['Matrícula'].sum():,}")
c4.metric("Deserción promedio", f"{filtrado['Tasa de deserción (%)'].mean():.1f}%")

st.divider()

# Visualizaciones
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Registros por departamento")
    conteo_depto = (
        filtrado["Departamento"].value_counts()
        .rename_axis("Departamento")
        .reset_index(name="Número de registros")
    )
    fig_depto = px.bar(
        conteo_depto,
        x="Departamento",
        y="Número de registros",
        color="Número de registros",
        title="Distribución de observaciones",
        text_auto=True
    )
    fig_depto.update_layout(xaxis_tickangle=-35, coloraxis_showscale=False)
    st.plotly_chart(fig_depto, use_container_width=True)

with col2:
    st.markdown("### Matrícula por sector")
    fig_sector = px.box(
        filtrado,
        x="Sector",
        y="Matrícula",
        color="Sector",
        points="all",
        title="Distribución de matrícula"
    )
    st.plotly_chart(fig_sector, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.markdown("### Tasa de deserción por nivel")
    desercion_nivel = (
        filtrado.groupby("Nivel de formación", as_index=False)
        ["Tasa de deserción (%)"].mean()
    )
    fig_desercion = px.bar(
        desercion_nivel,
        x="Nivel de formación",
        y="Tasa de deserción (%)",
        color="Nivel de formación",
        title="Promedio de deserción según nivel",
        text_auto=".1f"
    )
    fig_desercion.update_layout(showlegend=False)
    st.plotly_chart(fig_desercion, use_container_width=True)

with col4:
    st.markdown("### Matrícula y deserción")
    fig_dispersion = px.scatter(
        filtrado,
        x="Matrícula",
        y="Tasa de deserción (%)",
        color="Sector",
        symbol="Nivel de formación",
        hover_data=["Departamento"],
        title="Relación entre matrícula y deserción"
    )
    st.plotly_chart(fig_dispersion, use_container_width=True)

# Tabla y resumen estadístico
st.divider()
st.markdown("### Datos filtrados")
st.dataframe(filtrado, use_container_width=True, hide_index=True)

st.markdown("### Resumen estadístico")
st.dataframe(
    filtrado[["Matrícula", "Tasa de deserción (%)"]].describe().round(2),
    use_container_width=True
)

# Correlación
st.markdown("### Correlación entre variables numéricas")
correlacion = filtrado[["Matrícula", "Tasa de deserción (%)"]].corr()
fig_corr = px.imshow(
    correlacion,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    aspect="auto",
    title="Matriz de correlación"
)
st.plotly_chart(fig_corr, use_container_width=True)

# Descarga
csv = df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="⬇️ Descargar los 100 registros (CSV)",
    data=csv,
    file_name="datos_educacion_superior_colombia.csv",
    mime="text/csv"
)

st.caption("Nota metodológica: todos los registros se generan aleatoriamente al iniciar la aplicación.")
