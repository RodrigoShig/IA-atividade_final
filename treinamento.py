import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

print("Carregando e processando os dados...")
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
y = df["h1n1_vaccine"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("Iniciando o treinamento da Rede Neural...")
model = Sequential()
model.add(Dense(32, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

print("\nGerando Gráficos de Treinamento...")
# GRÁFICO 1: Loss e Acurácia
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Treino', color='blue')
plt.plot(history.history['val_accuracy'], label='Validação', color='orange')
plt.title('Acurácia ao longo das Épocas')
plt.ylabel('Acurácia')
plt.xlabel('Época')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Treino (Erro)', color='blue')
plt.plot(history.history['val_loss'], label='Validação (Erro)', color='orange')
plt.title('Função de Perda (Loss)')
plt.ylabel('Loss (Binary Crossentropy)')
plt.xlabel('Época')
plt.legend()
plt.tight_layout()
plt.savefig('resultados/grafico_treinamento.png')
plt.close()

print("\nGerando Matriz de Confusão e Relatório...")
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob >= 0.5).astype(int)

print("\n" + "="*50)
print("RELATÓRIO DE CLASSIFICAÇÃO (TEST SET)")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Hesitou/Não Tomou (0)', 'Tomou (1)']))

# GRÁFICO 2: Matriz de Confusão
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Não Tomou', 'Tomou'])
disp.plot(cmap='Blues', values_format='d')
plt.title('Matriz de Confusão')
plt.savefig('resultados/matriz_confusao.png')
plt.close()

model.save("models/modelo_vacinacao.h5")
print("\nSucesso! Arquivos gerados:")
print("- models/modelo_vacinacao.h5")
print("- resultados/grafico_treinamento.png")
print("- resultados/matriz_confusao.png")