"""
Aplicación de predicción de la calificación del examen.
Ejecutar:  pip install -r requirements.txt   y   streamlit run app.py
Necesita en la misma carpeta: student_exam_scores.csv
"""
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

VARIABLES = ["hours_studied", "sleep_hours", "attendance_percent", "previous_scores"]


@st.cache_resource
def entrenar_modelo():
    # Mismo modelo del cuaderno: regresión lineal múltiple, 80 % entrenamiento
    df = pd.read_csv("student_exam_scores.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df[VARIABLES], df["exam_score"], test_size=0.2, random_state=42)
    return LinearRegression().fit(X_train, y_train)


modelo = entrenar_modelo()

st.title("¿Qué factores determinan tu desempeño?")
st.write("Ingresa tus datos para estimar tu calificación del examen.")

horas_estudio = st.slider("Horas de estudio", 1.0, 12.0, 6.0, 0.5)
horas_sueno = st.slider("Horas de sueño", 4.0, 9.0, 7.0, 0.5)
asistencia = st.slider("Asistencia (%)", 50.0, 100.0, 80.0, 1.0)
calif_previa = st.slider("Calificación previa", 40, 95, 70, 1)

if st.button("Predecir"):
    entrada = pd.DataFrame([[horas_estudio, horas_sueno, asistencia, calif_previa]], columns=VARIABLES)
    prediccion = modelo.predict(entrada)[0]
    st.success(f"Calificación estimada: {prediccion:.2f}")
