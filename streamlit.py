import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import io
import os

# Intent: Cargar un modelo Keras/TensorFlow si existe, permitir subir o tomar una foto,
# preprocesarla (grayscale/resizing), predecir la letra ASL y mostrar probabilidades.
##lista de letras
DEFAULT_LABELS = [
    'A','B','C','D','E','F','G','H','I','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y'
]
##cargar modelo con caché deja guardado en memoria
@st.cache_resource
def load_model(path="best_asl_model.h5"):
    
    try:
        from tensorflow.keras.models import load_model as _load_model
        model = _load_model(path)
        return model
    except Exception as e:
        return None

##leer tamaño esperado por el modelo)
def get_target_size_from_model(model):
    # intenta inferir tamaño de entrada del modelo: (None, H, W, C) o (None, C, H, W)
    try:
        shape = model.input_shape
        # shape puede ser (None, H, W, C) o (None, H, W) si omitieron canal
        if len(shape) >= 3:
            # Ignorar la dimensión batch (None)
            h = shape[1]
            w = shape[2] if len(shape) >= 3 else shape[1]
            # si h es None, fallback a 28
            if h is None:
                h = 28
            if w is None:
                w = h
            return (int(h), int(w))
    except Exception:
        pass
    return (28, 28)

##preparar la imagen para predecir

def preprocess_image(pil_image: Image.Image, target_size=(28,28), to_grayscale=True):
    # Convertir a grayscale si es necesario, redimensionar y normalizar
    if to_grayscale:
        pil_image = ImageOps.grayscale(pil_image)
    pil_image = pil_image.resize(target_size)
    arr = np.array(pil_image).astype('float32') / 255.0
    # si modelo espera canal único, reshape a (H,W,1)
    if arr.ndim == 2:
        arr = arr.reshape((target_size[0], target_size[1], 1))
    return np.expand_dims(arr, axis=0)

##hacer predicción y organizar resultados)
def predict_and_format(model, img_array, labels=DEFAULT_LABELS, topk=5):
    preds = model.predict(img_array)
    probs = preds[0]
    idx_sorted = np.argsort(probs)[::-1]
    top_idx = idx_sorted[:topk]
    results = [(labels[i] if i < len(labels) else str(i), float(probs[i])) for i in top_idx]
    best = results[0]
    return best, results, probs

#estructura visual de la app)

##Configura:titulo, descripcionEsto es toda la experiencia de usuario.

# --- Streamlit UI ---
st.set_page_config(page_title="Traductor ASL - Demo", layout="centered")
st.title("🔤 Traductor de Letras ASL - Demo")

st.markdown(
    "Sube una imagen con una letra en lenguaje de señas o utiliza la cámara (si tu navegador lo permite)."
)

model = load_model("best_asl_model.h5")
##Permite elegir fuente: subir archivo, cámara o imagen de ejemplo
with st.sidebar:
    st.header("Configuración")
    source = st.radio("Fuente de imagen:", ("Subir imagen", "Cámara (local)", "Imagen de ejemplo (si existe)"))
    topk = st.slider("Número de probabilidades a mostrar (top-k)", min_value=1, max_value=10, value=5)
    show_probs = st.checkbox("Mostrar gráfico de probabilidades", value=True)

uploaded_file = None
cam_image = None
sample_path = None
##Manejo de entrada de imagen
if source == "Subir imagen":
    uploaded_file = st.file_uploader("Elige una imagen", type=["png","jpg","jpeg"])
elif source == "Cámara (local)":
    try:
        cam_image = st.camera_input("Toma una foto")
    except Exception:
        st.info("La entrada de cámara no está disponible en este entorno. Usa 'Subir imagen' en su lugar.")
elif source == "Imagen de ejemplo (si existe)":
    # buscar una posible imagen ejemplo en el directorio dataset
    posibles = []
    for root, dirs, files in os.walk('.'):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                posibles.append(os.path.join(root, f))
        if len(posibles) > 50:
            break
    if len(posibles) > 0:
        sample_path = st.selectbox("Selecciona una imagen de ejemplo", posibles[:200])
    else:
        st.info("No se encontraron imágenes de ejemplo en el proyecto.")
##Inicializar la variable imagen esto crea la variable donde ALLÍ se va a guardar la imagen final que será usada para predecir.
image = None
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
    except Exception:
        st.error("No pude leer la imagen subida. Asegúrate de que sea un archivo de imagen válido.")
elif cam_image is not None:
    # cam_image es un UploadedFile-like
    try:
        image = Image.open(io.BytesIO(cam_image.getvalue()))
    except Exception:
        st.error("Error leyendo la imagen de la cámara.")
elif sample_path:
    try:
        image = Image.open(sample_path)
    except Exception:
        st.error("No pude abrir la imagen de ejemplo seleccionada.")
##Mostrar imagen cuando ya se obtuvo la imagen que se usará para predecir.
if image is not None:
    st.subheader("Imagen")
    st.image(image, use_column_width=False)
##Verificar si el modelo está cargado
    if model is None:
        st.warning(
            "No se encontró `best_asl_model.h5` en el directorio del proyecto o falló su carga.\n" \
            "Coloca el archivo `best_asl_model.h5` en la misma carpeta donde está `streamlit.py` y recarga la página."
        )
        ##si el modelo no existe → se detiene todo
        ##Procesar imagen y mandar a modelo
    else:
        target_size = get_target_size_from_model(model)
        img_arr = preprocess_image(image, target_size=target_size, to_grayscale=True)
        ##Predicción
        try:
            best, results, probs = predict_and_format(model, img_arr, labels=DEFAULT_LABELS, topk=topk)
            letra_pred, confianza = best[0], best[1]
            st.success(f"Predicción: {letra_pred}  —  Confianza: {confianza*100:.2f}%")

            if show_probs:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(6,3))
                names = [r[0] for r in results]
                vals = [r[1] for r in results]
                bars = plt.bar(names, vals, color='skyblue')
                plt.ylim(0,1)
                plt.title('Top-'+str(topk)+' probabilidades')
                plt.ylabel('Probabilidad')
                for bar, v in zip(bars, vals):
                    plt.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v*100:.1f}%", ha='center')
                st.pyplot(plt)

            # Mostrar todas las probabilidades (opcional)
            if st.checkbox("Mostrar todas las probabilidades (ordenadas)"):
                import pandas as pd
                all_probs = {f"{i}": float(p) for i,p in enumerate(probs)}
                df = pd.DataFrame.from_dict(all_probs, orient='index', columns=['probability'])
                df['label'] = df.index.map(lambda i: DEFAULT_LABELS[int(i)] if int(i) < len(DEFAULT_LABELS) else str(i))
                df = df.sort_values('probability', ascending=False)
                st.dataframe(df.reset_index(drop=True).head(50))

        except Exception as e:
            st.error(f"Error durante la predicción: {e}")
else:
    st.info("Sube una imagen o toma una foto para obtener una predicción.")

st.markdown("---")
st.markdown("Notas: el modelo debe esperar imágenes en escala de grises; el script intenta detectar el tamaño de entrada desde el modelo. Si las etiquetas no coinciden, ajusta `DEFAULT_LABELS` en `streamlit.py`.")
