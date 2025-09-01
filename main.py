
import joblib
import streamlit as st
import pandas as pd

# --- Configuración de la Página ---
# Esto debe ser lo primero que se ejecute en el script.
st.set_page_config(
    page_title="Predictor de % de silica concentrada",
    page_icon="🧪",
    layout="wide"
)

# --- Carga del Modelo ---
# Usamos @st.cache_resource para que el modelo se cargue solo una vez y se mantenga en memoria,
# lo que hace que la aplicación sea mucho más rápida.
@st.cache_resource
def load_model(model_path):
    """Carga el modelo entrenado desde un archivo .joblib."""
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error(f"Error: No se encontró el archivo del modelo en {model_path}. Asegúrate de que el archivo del modelo esté en el directorio correcto.")
        return None

# Cargamos nuestro modelo campeón. Streamlit buscará en la ruta 'model_mineria.joblib'.
model = load_model('model_mineria.joblib')

# --- Barra Lateral para las Entradas del Usuario ---
with st.sidebar:
    st.header("⚙️ Parámetros de Entrada (Minería)")
    st.markdown("""
    Selecciona los valores de **Amina Flow**, **Flotation Column 01 Air Flow** y **% Iron Concentrate**.
    El modelo predecirá el **% Silica Concentrate** esperado.
    """)

    # Slider para Amina Flow
    amina_flow = st.slider(
        label='Amina Flow',
        min_value=300,
        max_value=650,
        value=540, # Valor inicial
        step=0.1
    )
    st.caption("Cantidad de reactivo amina utilizado en el proceso de flotación.")

    # Slider para Flotation Column 01 Air Flow
    air_flow = st.slider(
        label='Flotation Column 01 Air Flow',
        min_value=240.0, 
        max_value=260.0,
        value=250.0, 
        step=0.1
    )
    st.caption("Caudal de aire inyectado en la columna de flotación.")


    # Slider para % Iron Concentrate
    iron_conc = st.slider(
        label='% Iron Concentrate',
        min_value=60.0, 
        max_value=70.0,
        value=66.5, 
        step=0.01
    )
    st.caption("Porcentaje de hierro en el concentrado. Variable de entrada para la predicción.")

# --- Contenido de la Página Principal ---
st.title("🧪 Predictor de % Silica Concentrate en Proceso de Flotación")
st.markdown("""
¡Bienvenido! Esta aplicación utiliza un modelo de *machine learning* para predecir el **% de Sílica Concentrada** en el concentrado final, basándose en variables operativas clave del proceso de flotación.

**Esta herramienta puede ayudar a los ingenieros de procesos y operadores a:**
- **Optimizar** el uso de reactivos y el flujo de aire en la columna de flotación.  
- **Predecir** cómo los cambios en el flujo de amina, aire o % de hierro afectan la recuperación de sílica.  
- **Mejorar** la toma de decisiones al simular diferentes escenarios antes de aplicarlos en planta.  
""")

# --- Lógica de Predicción ---
# Solo intentamos predecir si el modelo se ha cargado correctamente.
if model is not None:
    # El botón principal que el usuario presionará para obtener un resultado.
    if st.button('🚀 Predecir % Silica Concentrate', type="primary"):
        # Creamos un DataFrame de pandas con las entradas del usuario.
        # ¡Es crucial que los nombres de las columnas coincidan exactamente con los que el modelo espera!
        df_input = pd.DataFrame({
        'Amina Flow': [amina_flow],
        'Flotation Column 01 Air Flow': [air_flow],
        '% Iron Concentrate': [iron_conc]
        })

        # Hacemos la predicción
        try:
            prediction_value = model.predict(df_input)
            st.subheader("📈 Resultado de la Predicción")
            # Mostramos el resultado en un cuadro de éxito, formateado a dos decimales.
            st.success(f"**% Silica Concentrate Predicho:** `{prediction_value[0]:.2f}%`")
            st.info("Este valor representa el porcentaje estimado de sílica en el concentrado final.")
        except Exception as e:
            st.error(f"Ocurrió un error durante la predicción: {e}")
else:
    st.warning("El modelo no pudo ser cargado. Por favor, verifica la ruta del archivo del modelo.")

st.divider()

# --- Sección de Explicación ---
with st.expander("ℹ️ Sobre la Aplicación"):
    st.markdown("""
    **¿Cómo funciona?**

    1. **Datos de Entrada:** Proporcionas los parámetros operativos clave del proceso de flotación usando los deslizadores en la barra lateral (Amina Flow, Flotation Column 01 Air Flow y % Iron Concentrate).
    2. **Predicción:** El modelo de *machine learning* pre-entrenado recibe estas entradas y calcula el valor esperado de % Silica Concentrate en el concentrado final, basándose en los patrones aprendidos de datos históricos.
    3. **Resultado:** La aplicación muestra el porcentaje predicho de sílica concentrada, lo que ayuda a entender el impacto de los cambios en las condiciones de operación.

    **Detalles del Modelo:**

    * **Tipo de Modelo:** `Regression Model` (XGBoost Optimizado u otro regresor, según tu entrenamiento).
    * **Propósito:** Predecir el valor continuo de `% Silica Concentrate` en el concentrado.
    * **Características Usadas:** `Amina Flow`, `Flotation Column 01 Air Flow`, `% Iron Concentrate`.
    """)
