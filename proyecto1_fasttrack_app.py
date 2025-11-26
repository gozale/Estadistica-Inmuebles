# proyecto1_fasttrack_app.py
# Streamlit app for Caso 1 – FastTrack Logistics (ANOVA + correlación + regresión)

import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Caso 1 – FastTrack Logistics", layout="wide")

st.title("🚚 Caso 1 – FastTrack Logistics")
st.caption("Optimización de rutas y eficiencia de combustible")

# -----------------------
# Carga de datos SIEMPRE LOCAL
# -----------------------
try:
    df = pd.read_csv("LogisticsTransportData.csv", encoding="latin1")
except FileNotFoundError:
    st.error(
        "No se encontró el archivo `LogisticsTransportData.csv`.\n\n"
        "Colócalo en la **misma carpeta** que este script y vuelve a ejecutar."
    )
    st.stop()

# Arreglo de texto raro en Tipo_Ruta (si aparece)
if "Tipo_Ruta" in df.columns:
    df["Tipo_Ruta"] = df["Tipo_Ruta"].replace({"Monta¤a": "Montaña"})

st.success(f"✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

st.subheader("👀 Vista rápida")
st.dataframe(df.head())

# -----------------------
# 1. ANOVA (según rúbrica)
# -----------------------
st.header("1️⃣ ANOVA: Consumo vs Tipo de Ruta")

if not {"Consumo_Litros", "Tipo_Ruta"}.issubset(df.columns):
    st.error("El dataset debe tener las columnas 'Consumo_Litros' y 'Tipo_Ruta'.")
else:
    col_a1, col_a2 = st.columns(2)

    with col_a1:
        st.markdown("**Estadísticas descriptivas por tipo de ruta**")
        desc = (
            df.groupby("Tipo_Ruta")["Consumo_Litros"]
              .agg(["count", "mean", "std"])
              .rename(columns={"count": "n", "mean": "media", "std": "desv_est"})
        )
        st.dataframe(desc)

    with col_a2:
        st.markdown("**Ejecutar ANOVA (todos los datos)**")
        if st.button("Calcular ANOVA global"):
            grupos = [
                g["Consumo_Litros"].values
                for _, g in df.groupby("Tipo_Ruta")
                if len(g) > 1
            ]
            if len(grupos) >= 2:
                F, p = stats.f_oneway(*grupos)
                st.write(f"**F:** {F:.4f}")
                st.write(f"**p-valor:** {p:.4e}")
                if p < 0.05:
                    st.success("Hay diferencias significativas entre al menos un par de rutas (p < 0.05).")
                else:
                    st.info("No se observan diferencias significativas (p ≥ 0.05).")
            else:
                st.warning("No hay suficientes grupos para ANOVA.")

    st.markdown("---")
    st.markdown("### 🎲 ANOVA con submuestra aleatoria")
    st.caption("Sirve para jugar con tamaños de muestra y ver cómo cambian F y el p-valor.")

    n_sample = st.slider("Tamaño de la submuestra aleatoria", 30, min(200, len(df)), 60, 10)

    if st.button("Calcular ANOVA con submuestra aleatoria"):
        sub = df.sample(n=n_sample, random_state=None)
        grupos_sub = [
            g["Consumo_Litros"].values
            for _, g in sub.groupby("Tipo_Ruta")
            if len(g) > 1
        ]
        if len(grupos_sub) >= 2:
            F_s, p_s = stats.f_oneway(*grupos_sub)
            st.write(f"**F (submuestra):** {F_s:.4f}")
            st.write(f"**p-valor (submuestra):** {p_s:.4e}")
            st.caption("Mueve el tamaño de la muestra y vuelve a ejecutar para ver variación.")
        else:
            st.warning("La submuestra no tuvo suficientes grupos distintos. Intenta con un tamaño mayor.")

# -----------------------
# 2. Correlación (según rúbrica)
# -----------------------
st.header("2️⃣ Correlación entre variables numéricas")

num_cols = [c for c in df.columns if df[c].dtype != "object"]
if len(num_cols) < 2:
    st.warning("No hay suficientes variables numéricas para calcular correlación.")
else:
    st.write("Variables numéricas detectadas:", ", ".join(num_cols))
    corr = df[num_cols].corr()
    st.dataframe(corr.style.format("{:.2f}"))

    if "Consumo_Litros" in corr.columns:
        target_corr = corr["Consumo_Litros"].drop("Consumo_Litros")
        if not target_corr.empty:
            best_var = target_corr.abs().idxmax()
            st.info(f"La variable **más relacionada con el consumo** es: **{best_var}**.")

# -----------------------
# 3. Regresión lineal múltiple
# -----------------------
st.header("3️⃣ Regresión lineal múltiple")

needed = {"Consumo_Litros", "Peso_Carga_Ton", "Velocidad_Promedio_kmh"}
if not needed.issubset(df.columns):
    st.error("Se requieren las columnas 'Consumo_Litros', 'Peso_Carga_Ton' y 'Velocidad_Promedio_kmh'.")
else:
    df_reg = df.dropna(subset=list(needed)).copy()

    X = df_reg[["Peso_Carga_Ton", "Velocidad_Promedio_kmh"]]
    y = df_reg["Consumo_Litros"]

    model = LinearRegression()
    model.fit(X, y)

    r2 = model.score(X, y)
    b0 = model.intercept_
    b1, b2 = model.coef_

    st.write(f"**R² del modelo (sobre todos los datos limpios):** {r2:.3f}")
    st.write("**Ecuación estimada:**")

    # 🔧 ARREGLO DEL ERROR: construimos la ecuación sin {} dentro de un f-string
    eq = (
        r"\text{Consumo} = "
        + f"{b0:.3f}"
        + r" + "
        + f"{b1:.3f}"
        + r" \times \text{Peso\_Carga\_Ton}"
        + r" + "
        + f"{b2:.3f}"
        + r" \times \text{Velocidad\_Promedio\_kmh}"
    )
    st.latex(eq)

    st.markdown("---")
    st.markdown("### 🔮 Predicción interactiva")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        peso_in = st.slider("Peso de carga (toneladas)", 5.0, 30.0, 15.0, 0.5)
    with col_p2:
        vel_in = st.slider("Velocidad promedio (km/h)", 30.0, 110.0, 80.0, 1.0)

    if st.button("Calcular consumo estimado"):
        y_pred = model.predict([[peso_in, vel_in]])[0]
        st.success(f"Consumo estimado: **{y_pred:.2f} litros**")

    st.markdown("### 🎲 Ejemplo aleatorio desde el dataset")
    st.caption("Toma un viaje real del dataset, muestra sus variables y lo estima con el modelo.")

    if st.button("Tomar viaje aleatorio y estimar consumo"):
        row = df_reg.sample(1).iloc[0]
        peso_r = float(row["Peso_Carga_Ton"])
        vel_r = float(row["Velocidad_Promedio_kmh"])
        real = float(row["Consumo_Litros"])
        est = float(model.predict([[peso_r, vel_r]])[0])

        st.write(f"**Peso:** {peso_r} ton")
        st.write(f"**Velocidad:** {vel_r} km/h")
        st.write(f"**Consumo real:** {real:.2f} litros")
        st.write(f"**Consumo estimado por el modelo:** {est:.2f} litros")
        st.caption("Puedes dar clic varias veces para ver distintos casos.")
