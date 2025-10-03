# Codigo sem dashboard:

# ML completo para detecção de exoplanetas
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ==========================================
# Dataset simulado com colunas em português
# ==========================================
# Fluxo (medida de brilho) simplificada em resumo de quedas
# Periodicidade, duração e profundidade (representando as features extraídas de curvas de luz)
dados = {
    "nome_estrela": [
        "Kepler-22b","Kepler-69c","Kepler-62f","HD-209458-b","GJ-1214-b",
        "Estrela-Falsa-1","Estrela-Falsa-2","Estrela-Falsa-3"
    ],
    "periodo_orbital_dias": [289.9, 242.5, 267.3, 3.5, 1.6, 100.0, 50.0, 400.0],
    "duracao_transito_horas": [12.0, 8.0, 10.0, 3.0, 2.5, 0.5, 0.3, 0.7],
    "profundidade_luz": [0.02, 0.015, 0.01, 0.12, 0.025, 0.002, 0.001, 0.003],
    "exoplaneta": [1, 1, 1, 1, 1, 0, 0, 0]  # 1 = planeta, 0 = falso positivo
}

# Criar DataFrame
df = pd.DataFrame(dados)

# ==========================================
# Separar features e target
# ==========================================
X = df[["periodo_orbital_dias","duracao_transito_horas","profundidade_luz"]]
y = df["exoplaneta"]

# ==========================================
# Divisão treino/teste
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ==========================================
# Treinar modelo
# ==========================================
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# ==========================================
# Avaliar modelo
# ==========================================
y_pred = modelo.predict(X_test)
print("=== Relatório de Classificação ===")
print(classification_report(y_test, y_pred))

# ==========================================
# Testar previsão com nova estrela
# ==========================================
nova_estrela = pd.DataFrame({
    "periodo_orbital_dias": [250],
    "duracao_transito_horas": [9],
    "profundidade_luz": [0.012]
})

previsao = modelo.predict(nova_estrela)[0]
if previsao == 1:
    print("✅ Este candidato tem características de um EXOPLANETA!")
else:
    print("❌ Este candidato provavelmente NÃO é um exoplaneta.")


#Codigo com dashboard -> Streamlit 

# ==========================================
# exoplanet_dashboard.py
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# ==========================================
# 1. Dataset simulado (substituir por dados reais depois)
# ==========================================
dados = {
    "nome_estrela": [
        "Kepler-22b","Kepler-69c","Kepler-62f","HD-209458-b","GJ-1214-b",
        "Estrela-Falsa-1","Estrela-Falsa-2","Estrela-Falsa-3"
    ],
    "periodo_orbital_dias": [289.9, 242.5, 267.3, 3.5, 1.6, 100.0, 50.0, 400.0],
    "duracao_transito_horas": [12.0, 8.0, 10.0, 3.0, 2.5, 0.5, 0.3, 0.7],
    "profundidade_luz": [0.02, 0.015, 0.01, 0.12, 0.025, 0.002, 0.001, 0.003],
    "exoplaneta": [1, 1, 1, 1, 1, 0, 0, 0]  # 1 = planeta, 0 = falso positivo
}

df = pd.DataFrame(dados)

# ==========================================
# 2. Treinar modelo ML
# ==========================================
X = df[["periodo_orbital_dias","duracao_transito_horas","profundidade_luz"]]
y = df["exoplaneta"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

# ==========================================
# 3. Streamlit Interface
# ==========================================
st.set_page_config(page_title="🔭 Caça a Exoplanetas", layout="wide")
st.title("🔭 Dashboard: Caça a Exoplanetas")

st.markdown("""
Este dashboard permite testar candidatos a exoplanetas com base em **período orbital**, 
**duração do trânsito** e **profundidade de luz**.
""")

# -------------------------
# Input do usuário
# -------------------------
st.sidebar.header("Teste um novo candidato")
periodo = st.sidebar.number_input("Período orbital (dias)", value=100.0)
duracao = st.sidebar.number_input("Duração do trânsito (horas)", value=1.0)
profundidade = st.sidebar.number_input("Profundidade da queda de luz", value=0.01)

if st.sidebar.button("🔍 Verificar candidato"):
    nova_estrela = pd.DataFrame({
        "periodo_orbital_dias":[periodo],
        "duracao_transito_horas":[duracao],
        "profundidade_luz":[profundidade]
    })
    previsao = modelo.predict(nova_estrela)[0]
    if previsao == 1:
        st.success("🌍 Este candidato tem características de um **EXOPLANETA**!")
    else:
        st.error("❌ Este candidato provavelmente **NÃO é um exoplaneta**.")

# -------------------------
# Dashboard com visualizações
# -------------------------
st.subheader("📊 Estatísticas do Dataset")

# Tabela
st.dataframe(df)

# Histogramas
st.subheader("📈 Distribuição das Features")
fig, axs = plt.subplots(1,3, figsize=(15,4))

axs[0].hist(df["periodo_orbital_dias"], bins=10, color='skyblue')
axs[0].set_title("Período orbital (dias)")

axs[1].hist(df["duracao_transito_horas"], bins=10, color='salmon')
axs[1].set_title("Duração do trânsito (horas)")

axs[2].hist(df["profundidade_luz"], bins=10, color='lightgreen')
axs[2].set_title("Profundidade da luz")

st.pyplot(fig)

# -------------------------
# Curvas de luz simuladas
# -------------------------
st.subheader("🌟 Curvas de luz simuladas")
st.write("Cada estrela com trânsito de exoplaneta ou não.")

for i, row in df.iterrows():
    st.markdown(f"**{row['nome_estrela']}**")
    # Simular curva de luz
    tempo = np.linspace(0, row["periodo_orbital_dias"], 100)
    fluxo = np.ones(100)
    if row["exoplaneta"] == 1:
        # Simula queda periódica
        indices_queda = (tempo % row["periodo_orbital_dias"] < row["duracao_transito_horas"])
        fluxo[indices_queda] -= row["profundidade_luz"]
    st.line_chart(pd.DataFrame({"Fluxo": fluxo, "Tempo (dias)": tempo}).set_index("Tempo (dias)"))

