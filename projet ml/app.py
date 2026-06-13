import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import numpy as np
import cv2
import joblib
from PIL import Image
import tensorflow as tf

# Obtenir le répertoire du script courant
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    /* Ajout du fond bleuté */
    .stApp {
        background-color: ##242430;
    }
    
    .pred-box {
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .header-style {
        font-family: 'Inter', sans-serif;
        color: #2F3542;
    }
    .highlight {
        color: #FF4757;
        font-weight: bold;
    }
    .stProgress .st-bo {
        background-color: #2ED573;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD CACHED RESOURCES
# ==========================================
@st.cache_resource
def load_models():
    """Load Scikit-learn models & PCA Transformer"""
    try:
        pca = joblib.load(os.path.join(SCRIPT_DIR, "pca_transformer.pkl"))
        svm_pca = joblib.load(os.path.join(SCRIPT_DIR, "best_model_pca.pkl"))
        svm_cnn = joblib.load(os.path.join(SCRIPT_DIR, "best_model_cnn.pkl"))
        return pca, svm_pca, svm_cnn
    except FileNotFoundError:
        st.error(" Fichiers de modèles introuvables. Vérifiez que pca_transformer.pkl, best_model_pca.pkl et best_model_cnn.pkl ont bien été générés.")
        st.stop()

@st.cache_resource
def load_vgg16():
    """Load VGG16 minimal architecture for feature extraction"""
    base_model = VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))
    feature_extractor = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D()
    ])
    return feature_extractor

pca, svm_pca, svm_cnn = load_models()
vgg16_extractor = load_vgg16()

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_COLORS = ['#FF4757', '#FFA502', '#2ED573', '#1E90FF']

# ==========================================
# MAIN INTERFACE
# ==========================================
if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_uploaded' not in st.session_state:
    st.session_state.last_uploaded = None

st.title(" Interface de Détection de Tumeurs Cérébrales")
st.markdown("Cette application compare en temps réel : L'**Approche Classique (PCA + SVM)** et l'**Approche Deep Learning (CNN VGG16 + SVM)**.")

uploaded_file = st.file_uploader(" Chargez une image IRM (JPG, PNG)...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    
    # 1. Read Image
    image_pil = Image.open(uploaded_file).convert("RGB")
    image_cv = np.array(image_pil)
    
    # Pre-process raw (128, 128)
    img_gray = cv2.cvtColor(image_cv, cv2.COLOR_RGB2GRAY)
    img_resized = cv2.resize(img_gray, (128, 128))
    img_norm = img_resized / 255.0  # Scale [0, 1] for our standard initial ML approach
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 1.5, 1.5])
    
    with col1:
        st.markdown("### Image Analysée")
        st.image(image_pil, use_container_width=True, caption="IRM Patient")
        
    # ==========================
    # PIPELINE 1 : PCA + SVM
    # ==========================
    with col2:
        st.markdown("### Pipeline Classique (PCA)")
        st.markdown("*Extraction ACP (95%) → SVM RBF*")
        
        # Format for PCA
        X_flat = img_norm.reshape(1, -1)#image->vecteur
        X_pca = pca.transform(X_flat)#reduire dimension
        
        # Predict
        pred_pca_idx = svm_pca.predict(X_pca)[0]#donne la classe predite
        prob_pca = svm_pca.predict_proba(X_pca)[0]#donne les probabilites
        
        pred_class_pca = CLASS_NAMES[pred_pca_idx]
        conf_pca = prob_pca[pred_pca_idx] * 100
        
        # Color Box
        color_pca = CLASS_COLORS[pred_pca_idx]
        st.markdown(f'<div class="pred-box" style="background-color: {color_pca};"><h2>{pred_class_pca.upper()}</h2><p>Confiance : {conf_pca:.2f}%</p></div>', unsafe_allow_html=True)
        
        # Probabilities chart
        st.write("Détails des probabilités :")
        for i, c_name in enumerate(CLASS_NAMES):
            st.progress(float(prob_pca[i]), text=f"{c_name.capitalize()} : {prob_pca[i]*100:.1f}%")

    # ==========================
    # PIPELINE 2 : CNN + SVM
    # ==========================
    with col3:
        st.markdown("### Pipeline Deep Learning")
        st.markdown("*Extraction VGG16 → SVM RBF*")
        
        # Format for CNN
        # VGG expects [0, 255], and 3 channels
        img_cnn = cv2.resize(img_gray, (128, 128))
        img_cnn_rgb = np.repeat(img_cnn[..., np.newaxis], 3, axis=-1)#gris->rgb
        img_cnn_rgb = img_cnn_rgb.astype("float32") # type float
        
        # Add batch dim
        img_cnn_batch = np.expand_dims(img_cnn_rgb, axis=0)# ajout dimension batch(nombre d'images)
        img_cnn_batch = preprocess_input(img_cnn_batch)#normalisation pour vgg
        
        features = vgg16_extractor.predict(img_cnn_batch, verbose=0)#extraction des caractéristiques avec cnn 
        #classification avec svm
        pred_cnn_idx = svm_cnn.predict(features)[0]# classe predite
        prob_cnn = svm_cnn.predict_proba(features)[0]# probabilites
        
        pred_class_cnn = CLASS_NAMES[pred_cnn_idx]
        conf_cnn = prob_cnn[pred_cnn_idx] * 100
        
        # Color Box
        color_cnn = CLASS_COLORS[pred_cnn_idx]
        st.markdown(f'<div class="pred-box" style="background-color: {color_cnn};"><h2>{pred_class_cnn.upper()}</h2><p>Confiance : {conf_cnn:.2f}%</p></div>', unsafe_allow_html=True)
        
        # Probabilities chart
        st.write("Détails des probabilités :")
        for i, c_name in enumerate(CLASS_NAMES):
            st.progress(float(prob_cnn[i]), text=f"{c_name.capitalize()} : {prob_cnn[i]*100:.1f}%")

    # Mise à jour de l'historique avec la nouvelle prédiction
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.last_uploaded != file_id:
        st.session_state.history.append({
            'filename': uploaded_file.name,
            'pred_pca': pred_class_pca.upper(),
            'conf_pca': conf_pca,
            'pred_cnn': pred_class_cnn.upper(),
            'conf_cnn': conf_cnn
        })
        st.session_state.last_uploaded = file_id

st.markdown("---")
st.markdown("###  Historique des prédictions")

if st.button("Vider l'historique"):
    st.session_state.history = []
    st.rerun()

if st.session_state.history:
    for item in reversed(st.session_state.history):
        st.markdown(f"**{item['filename']}**")
        st.caption(f" PCA: {item['pred_pca']} ({item['conf_pca']:.1f}%) | 🤖 DL: {item['pred_cnn']} ({item['conf_cnn']:.1f}%)")
        st.markdown("---")
else:
    st.info("Aucun historique")

