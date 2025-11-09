import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Diabetes",
    page_icon="🏥",
    layout="wide"
)

# Título y descripción
st.title("Sistema de Predicción de Diabetes")
st.markdown("""
Esta aplicación utiliza Machine Learning para predecir la probabilidad de diabetes tipo 2 
basándose en indicadores clínicos y biométricos.
""")

st.markdown("---")

# Cargar modelo y preprocesadores
@st.cache_resource
def load_model_and_preprocessors():
    model = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    imputer = joblib.load('imputer.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, scaler, imputer, feature_names

try:
    model, scaler, imputer, feature_names = load_model_and_preprocessors()
    st.success("Modelo cargado correctamente")
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")
    st.stop()

# Crear columnas para el formulario
st.subheader("Ingrese los datos del paciente")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Número de Embarazos",
        min_value=0,
        max_value=20,
        value=0,
        help="Número de veces que ha estado embarazada"
    )

    glucose = st.number_input(
        "Nivel de Glucosa (mg/dL)",
        min_value=0,
        max_value=300,
        value=120,
        help="Concentración de glucosa en plasma (0 = valor desconocido)"
    )

    blood_pressure = st.number_input(
        "Presión Arterial (mm Hg)",
        min_value=0,
        max_value=200,
        value=70,
        help="Presión arterial diastólica (0 = valor desconocido)"
    )

    skin_thickness = st.number_input(
        "Grosor de la Piel (mm)",
        min_value=0,
        max_value=100,
        value=20,
        help="Grosor del pliegue cutáneo del tríceps (0 = valor desconocido)"
    )

with col2:
    insulin = st.number_input(
        "Nivel de Insulina (μU/ml)",
        min_value=0,
        max_value=900,
        value=80,
        help="Insulina sérica de 2 horas (0 = valor desconocido)"
    )

    bmi = st.number_input(
        "Índice de Masa Corporal (BMI)",
        min_value=0.0,
        max_value=70.0,
        value=25.0,
        step=0.1,
        help="Peso en kg / (altura en m)² (0 = valor desconocido)"
    )

    diabetes_pedigree = st.number_input(
        "Función de Pedigrí de Diabetes",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        step=0.01,
        help="Función que representa la historia familiar de diabetes"
    )

    age = st.number_input(
        "Edad (años)",
        min_value=1,
        max_value=120,
        value=30,
        help="Edad del paciente en años"
    )

st.markdown("---")

# Botón de predicción
if st.button("Realizar Predicción", type="primary"):
    # Crear DataFrame con los datos ingresados
    input_data = pd.DataFrame({
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [blood_pressure],
        'SkinThickness': [skin_thickness],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [diabetes_pedigree],
        'Age': [age]
    })

    # Reemplazar 0s por NaN para imputación
    cols_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_to_replace:
        if input_data[col].iloc[0] == 0:
            input_data[col] = np.nan

    # Aplicar imputación
    input_data_imputed = pd.DataFrame(
        imputer.transform(input_data),
        columns=input_data.columns
    )

    # Aplicar escalado
    input_data_scaled = scaler.transform(input_data_imputed)

    # Realizar predicción
    prediction = model.predict(input_data_scaled)[0]
    prediction_proba = model.predict_proba(input_data_scaled)[0]

    # Mostrar resultados
    st.markdown("---")
    st.subheader("Resultados de la Predicción")

    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction == 1:
            st.error("POSITIVO PARA DIABETES")
        else:
            st.success("NEGATIVO PARA DIABETES")

    with col2:
        st.metric(
            "Probabilidad de NO tener Diabetes",
            f"{prediction_proba[0]*100:.2f}%"
        )

    with col3:
        st.metric(
            "Probabilidad de tener Diabetes",
            f"{prediction_proba[1]*100:.2f}%"
        )

    # Gráfico de probabilidades
    st.markdown("---")
    st.subheader("Visualización de Probabilidades")

    prob_df = pd.DataFrame({
        'Clase': ['No Diabética', 'Diabética'],
        'Probabilidad': prediction_proba
    })

    st.bar_chart(prob_df.set_index('Clase'))

    # Recomendaciones
    st.markdown("---")
    st.subheader("Recomendaciones")

    if prediction == 1:
        st.warning("""
        **IMPORTANTE:** Esta predicción sugiere un riesgo elevado de diabetes. Se recomienda:

        - Consultar con un médico especialista lo antes posible
        - Realizar pruebas de laboratorio completas
        - Monitorear regularmente los niveles de glucosa
        - Adoptar hábitos de vida saludables (dieta balanceada y ejercicio)

        Este sistema es una herramienta de apoyo y NO reemplaza el diagnóstico médico profesional.
        """)
    else:
        st.info("""
        **Resultado favorable:** La predicción sugiere un riesgo bajo de diabetes. Aún así:

        - Mantenga controles médicos periódicos
        - Continue con hábitos de vida saludables
        - Monitoree factores de riesgo como peso y presión arterial
        - Realice ejercicio regular y mantenga una dieta balanceada

        ℹLa prevención es la mejor estrategia para mantener una buena salud.
        """)

# Información adicional en la barra lateral
st.sidebar.title("Información")
st.sidebar.info("""
**Acerca de esta aplicación:**

Este sistema utiliza un modelo de Machine Learning entrenado con el 
Pima Indians Diabetes Dataset para predecir la probabilidad de diabetes tipo 2.

**Características del modelo:**
- Dataset: Pima Indians Diabetes
- Algoritmo: [El modelo seleccionado]
- Métricas de evaluación disponibles

**Nota importante:**
Esta herramienta es solo para fines educativos y de investigación. 
NO debe utilizarse como sustituto del diagnóstico médico profesional.
""")

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Desarrollado por:**  
Olmos Labastida Jesus Esteban
""")
