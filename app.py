import warnings
import logging
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

warnings.filterwarnings('ignore')

logging.getLogger('absl').setLevel(logging.ERROR)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


app = Flask(__name__)

print("Inicializando o servidor e calibrando o modelo...")

features = pd.read_csv('data/training_set_features.csv')
labels = pd.read_csv('data/training_set_labels.csv')
df = pd.merge(features, labels, on='respondent_id').drop('respondent_id', axis=1)

for col in df.select_dtypes(include=['int64', 'float64']).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

X = df.drop(["h1n1_vaccine", "seasonal_vaccine"], axis=1)
scaler = StandardScaler()
scaler.fit(X)

model = tf.keras.models.load_model("models/modelo_vacinacao.h5")

background = scaler.transform(X.sample(100, random_state=42))
explainer = shap.DeepExplainer(model, background)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        paciente_base = X.median().values.copy()
        
        idx_age = X.columns.get_loc("age_group")
        idx_edu = X.columns.get_loc("education")
        idx_recc = X.columns.get_loc("doctor_recc_h1n1")
        idx_mask = X.columns.get_loc("behavioral_face_mask")
        idx_risk = X.columns.get_loc("opinion_h1n1_risk")

        paciente_base[idx_age] = float(request.form.get("idade"))
        paciente_base[idx_edu] = float(request.form.get("escolaridade"))
        paciente_base[idx_recc] = float(request.form.get("recomendacao"))
        paciente_base[idx_mask] = float(request.form.get("mascara"))
        paciente_base[idx_risk] = float(request.form.get("risco"))

        paciente_scaled = scaler.transform([paciente_base])
        probabilidade = model.predict(paciente_scaled)[0][0]
        
        if probabilidade >= 0.5:
            predicao = "Alta probabilidade de tomar a vacina"
        else:
            predicao = "Baixa probabilidade de tomar a vacina"

        shap_values = explainer.shap_values(paciente_scaled)
        shap_flat = np.array(shap_values).flatten()
        
        plt.figure(figsize=(9, 5)) 
        
        valores_importancia = [
            shap_flat[idx_age], 
            shap_flat[idx_edu], 
            shap_flat[idx_recc], 
            shap_flat[idx_mask], 
            shap_flat[idx_risk]
        ]
        nomes_variaveis = [
            "Idade", 
            "Escolaridade", 
            "Recomendação Médica", 
            "Uso de Máscara", 
            "Percepção de Risco"
        ]
        
        cores = ['#005088' if val > 0 else '#e11d48' for val in valores_importancia]
        plt.barh(nomes_variaveis, valores_importancia, color=cores)
        plt.title("Explainable AI (SHAP): Impacto na Decisão")
        plt.axvline(0, color='black', linewidth=1)
        plt.xlabel("Impacto na Probabilidade")
        
        caminho_grafico = os.path.join('static', 'shap_plot.png')
        os.makedirs('static', exist_ok=True)
        plt.savefig(caminho_grafico, bbox_inches='tight')
        plt.close()

        return render_template("resultado.html", predicao=predicao, probabilidade=probabilidade, grafico_shap=caminho_grafico)

if __name__ == "__main__":
    print("Servidor no ar! Acesse no navegador: http://127.0.0.1:5000")
    app.run(debug=False)