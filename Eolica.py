import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression


st.write(''' # Predicción de la eficiencia energética de una turbina eólica ''')
st.image("turbina.jpg", caption="La energía eólica contribuye al ODS 7: Energía asequible y no contaminante.")

st.header('Datos de evaluación')

def user_input_features():
  # Entrada
  Velocidad = st.number_input('Velocidad del viento (m/s):', min_value=0.0, max_value=30.0, value=10.0, step=0.1)
  Temperatura = st.number_input('Temperatura ambiente (°C):', min_value=-10.0, max_value=45.0, value=20.0, step=0.1)
  Presion = st.number_input('Presión atmosférica (hPa):', min_value=950.0, max_value=1050.0, value=1013.0, step=0.1)

  user_input_data = {'Velocidad_Viento_ms': Velocidad,
                     'Temperatura_Ambiente_C': Temperatura,
                     'Presion_Atmosferica_hPa': Presion}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

datos = pd.read_csv('Energia_eolica_limpio.csv', encoding='latin-1')
datos = datos.dropna()
X = datos.drop(columns=['ID_Turbina', 'Eficiencia_Energetica_kWh'])
y = datos['Eficiencia_Energetica_kWh']

LR = LinearRegression()
LR.fit(X, y)

prediction = LR.predict(df)

st.subheader('Predicción')
st.write('La eficiencia energética esperada es de:', round(prediction[0], 2), 'kWh')
