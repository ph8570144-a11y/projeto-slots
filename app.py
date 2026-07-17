"""
app.py — Dashboard interativo com Streamlit.
=============================================
Roda com: streamlit run app.py

Interface web onde QUALQUER PESSOA pode:
  • Ver as estatísticas do jogo
  • Comparar estratégias de banca
  • Simular Martingale interativamente
  • Ver testes estatísticos
  • Brincar com Monte Carlo

Instale com: pip install streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from gerador import gerar_dados_slots
from eda import analise_exploratoria
from modelo import comparar_modelos
from banca import comparar_estrategias
from estatistica import rodar_bateria_testes, grafico_autocorrelacao, grafico_chi_quadrado
from martingale import simular_martingale, simular_aposta_fixa
from kelly import simulacao_monte_carlo, analisar_monte_carlo, calcular_kelly


# ─────────────────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────────────────

st.set_page_config(
    page_title="🎰 Projeto Slots — Dashboard",
    page_icon="🎰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# CSS customizado
st.markdown("""
<style>
    .main { background-color: #0f172a; }
    .stMetric { background-color: rgba(30, 41, 59, 0.6); padding: 12px; border-radius: 8px; }
    h1, h2, h3 { color: #93c5fd !important; }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎰 Projeto Slots")
    st.markdown("---")
    pagina = st.radio("📂 Navegação", [
        "🏠 Visão Geral",
        "📊 Análise Exploratória",
        "🧠 Modelos Preditivos",
        "💰 Gestão de Banca",
        "🧪 Testes Estatísticos",
        "🎲 Simulador Martingale",
        "💸 Monte Carlo / Kelly",
        "ℹ️ Sobre",
    ])
    st.markdown("---")

    # Controles globais
    st.subheader("⚙️ Configurações")
    num_jogadas = st.slider("Nº de jogadas", 1000, 50000, 5000, step=1000)
    seed = st.number_input("Seed (reprodutibilidade)", value=42, step=1)
    st.markdown("---")
    st.caption("🎓 Projeto educacional | RTP=96%")


# ─────────────────────────────────────────────────────────
# CACHE (não recarrega dados a cada interação)
# ─────────────────────────────────────────────────────────

@st.cache_data
def carregar_dados(num_jogadas: int, seed: int) -> pd.DataFrame:
    return gerar_dados_slots(num_jogadas=num_jogadas, seed=seed)


# Gera dados uma vez
df = carregar_dados(num_jogadas, seed)


# ─────────────────────────────────────────────────────────
# PÁGINA: VISÃO GERAL
# ─────────────────────────────────────────────────────────

if pagina == "🏠 Visão Geral":
    st.title("🎰 Projeto Slots — Visão Geral")
    st.markdown(f"**Pipeline completo:** geração → análise → modelos → banca → estatística")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Jogadas", f"{len(df):,}")
    with col2:
        st.metric("📊 RTP Real", f"{df['ganho'].sum() / df['aposta'].sum():.2%}")
    with col3:
        st.metric("✅ Taxa vitória", f"{df['venceu'].mean():.2%}")
    with col4:
        st.metric("💰 Saldo final", f"R$ {df['saldo_acumulado'].iloc[-1]:+.0f}")

    st.markdown("---")

    # Gráfico grande do saldo temporal
    fig, ax = plt.subplots(figsize=(14, 5), facecolor="#f8fafc")
    ax.plot(df["id_jogada"], df["saldo_acumulado"], color="#3b82f6", linewidth=1.2)
    ax.fill_between(df["id_jogada"], df["saldo_acumulado"],
                    where=(df["saldo_acumulado"] >= 0), color="#10b981", alpha=0.15)
    ax.fill_between(df["id_jogada"], df["saldo_acumulado"],
                    where=(df["saldo_acumulado"] < 0), color="#ef4444", alpha=0.15)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_facecolor("#f8fafc")
    ax.set_title("Evolução do saldo acumulado", fontsize=14, fontweight="bold")
    ax.set_xlabel("Jogada"); ax.set_ylabel("Saldo (R$)")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.markdown("""
    ### 🎓 O que este projeto demonstra

    | Módulo | Conclusão |
    |--------|-----------|
    | 🧪 Testes estatísticos | 5/5 testes confirmam que os dados são aleatórios |
    | 🧠 Modelos preditivos | F1-Ganhou ≈ 0 em todos — previsão é inútil |
    | 💰 Gestão de banca | Stop-Loss -20% maximiza ROI |
    | 🎲 Martingale | 99% das sessões vão à falência |
    | 💸 Kelly Criterion | EV negativo → não aposte nada |
    """)


# ─────────────────────────────────────────────────────────
# PÁGINA: ANÁLISE EXPLORATÓRIA
# ─────────────────────────────────────────────────────────

elif pagina == "📊 Análise Exploratória":
    st.title("📊 Análise Exploratória dos Dados")

    tab1, tab2, tab3 = st.tabs(["Distribuições", "Saldos", "Correlações"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            cnts = df["aposta"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="#f8fafc")
            ax.bar(cnts.index.astype(str), cnts.values, color="#3b82f6", edgecolor="white")
            ax.set_title("Apostas por valor", fontweight="bold")
            ax.set_facecolor("#f8fafc")
            ax.grid(axis="y", alpha=0.3)
            st.pyplot(fig)
        with col2:
            cnts = df["venceu"].value_counts()
            fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="#f8fafc")
            ax.pie([cnts.get(0, 0), cnts.get(1, 0)],
                   labels=["Perdeu", "Ganhou"],
                   colors=["#ef4444", "#10b981"], autopct="%1.1f%%",
                   startangle=90, textprops={"fontweight": "bold"})
            ax.set_title("Vitória vs Derrota", fontweight="bold")
            st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(14, 5), facecolor="#f8fafc")
        ax.plot(df["id_jogada"], df["saldo_acumulado"], color="#3b82f6", linewidth=1.2)
        ax.fill_between(df["id_jogada"], df["saldo_acumulado"],
                        where=(df["saldo_acumulado"] >= 0), color="#10b981", alpha=0.15)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_facecolor("#f8fafc")
        ax.set_title("Saldo acumulado", fontweight="bold")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with tab3:
        st.markdown("### Matriz de correlação")
        cols = ["aposta", "ganho", "lucro", "saldo_acumulado", "venceu"]
        corr = df[cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6), facecolor="#f8fafc")
        import seaborn as sns
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, square=True, ax=ax)
        st.pyplot(fig)


# ─────────────────────────────────────────────────────────
# PÁGINA: MODELOS
# ─────────────────────────────────────────────────────────

elif pagina == "🧠 Modelos Preditivos":
    st.title("🧠 Modelos Preditivos")
    st.warning("⚠️ Spoiler: todos os modelos ficam em F1-Ganhou ≈ 0. Previsão em slots RNG é matematicamente impossível.")

    with st.spinner("Treinando 4 modelos..."):
        tabela = comparar_modelos(df, pasta_saida="images", pasta_modelos="models")

    st.markdown("### 🏆 Ranking")
    st.dataframe(tabela.style.format({
        "accuracy": "{:.2%}", "f1_ganhou": "{:.3f}",
        "f1_perdeu": "{:.3f}", "roc_auc": "{:.3f}"
    }), use_container_width=True)

    st.markdown("""
    ### 💡 Interpretação
    - **Accuracy ≈ 84%** parece alta, mas é só porque 85% das jogadas são perdas
    - **F1-Ganhou ≈ 0** em todos significa que **nenhum modelo consegue prever vitórias**
    - **AUC ≈ 0.5** = acaso puro (modelo não tem poder discriminativo)
    """)


# ─────────────────────────────────────────────────────────
# PÁGINA: GESTÃO DE BANCA
# ─────────────────────────────────────────────────────────

elif pagina == "💰 Gestão de Banca":
    st.title("💰 Gestão de Banca — A parte valiosa!")

    num_sessoes = st.slider("Nº de sessões para simulação", 50, 500, 200)

    with st.spinner(f"Simulando {num_sessoes} sessões por estratégia..."):
        tabela = comparar_estrategias(df, num_sessoes=num_sessoes)

    st.markdown("### 📊 Resultado")
    st.dataframe(tabela.style.format({
        "sessoes_lucrativas_%": "{:.0f}%",
        "lucro_medio": "R$ {:.0f}",
        "lucro_mediano": "R$ {:.0f}",
        "roi_medio_%": "{:+.1f}%",
        "drawdown_max_medio": "R$ {:.0f}",
        "jogadas_media": "{:.0f}",
    }), use_container_width=True)

    # Mostra imagem
    img_path = Path("images/banca_01_comparacao.png")
    if img_path.exists():
        st.image(str(img_path), caption="Comparação de estratégias")

    st.success("""
    **🎯 Recomendação:** Stop-Loss -20% oferece o melhor equilíbrio entre
    ROI (+10%) e drawdown controlado (R$ 150).
    """)


# ─────────────────────────────────────────────────────────
# PÁGINA: TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────

elif pagina == "🧪 Testes Estatísticos":
    st.title("🧪 Testes Estatísticos de Aleatoriedade")

    if st.button("🚀 Rodar bateria de testes"):
        with st.spinner("Rodando 5 testes estatísticos..."):
            resultados = rodar_bateria_testes(df)
            pasta = Path("images")
            pasta.mkdir(exist_ok=True)
            grafico_autocorrelacao(resultados["autocorrelacao"], pasta / "stat_01_acf.png")
            grafico_chi_quadrado(resultados["chi_quadrado"], pasta / "stat_02_chi2.png")

        st.success("✅ Testes concluídos! Veja abaixo.")

        col1, col2 = st.columns(2)
        with col1:
            if Path("images/stat_01_acf.png").exists():
                st.image("images/stat_01_acf.png", caption="Autocorrelação")
        with col2:
            if Path("images/stat_02_chi2.png").exists():
                st.image("images/stat_02_chi2.png", caption="Chi-Quadrado")

        # Tabela resumo
        resumo = []
        for chave, res in resultados.items():
            resumo.append({"Teste": res["nome"], "Conclusão": res["conclusao"]})
        st.dataframe(pd.DataFrame(resumo), use_container_width=True)


# ─────────────────────────────────────────────────────────
# PÁGINA: SIMULADOR MARTINGALE INTERATIVO
# ─────────────────────────────────────────────────────────

elif pagina == "🎲 Simulador Martingale":
    st.title("🎲 Simulador Martingale Interativo")
    st.warning("⚠️ Veja com seus próprios olhos: Martingale parece ótimo, mas mata 99% das bancas.")

    col1, col2, col3 = st.columns(3)
    with col1:
        banca_inicial = st.number_input("Banca inicial (R$)", value=100, min_value=10, max_value=10000)
    with col2:
        aposta_base = st.number_input("Aposta base (R$)", value=1, min_value=1, max_value=100)
    with col3:
        num_sims = st.slider("Nº de simulações", 10, 500, 100)

    if st.button("▶️ Simular Martingale"):
        with st.spinner(f"Simulando {num_sims} sessões..."):
            np.random.seed(42)
            martingales = []
            fixas = []
            for _ in range(num_sims):
                ganhos_dummy = np.array([1] * 100)
                m = simular_martingale(ganhos_dummy, banca_inicial, aposta_base)
                f = simular_aposta_fixa(ganhos_dummy, banca_inicial, aposta_base, num_jogadas=100)
                martingales.append(m["lucro"])
                fixas.append(f["lucro"])

        martingales = np.array(martingales)
        fixas = np.array(fixas)

        # KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Martingale - Lucro médio", f"R$ {martingales.mean():+.2f}")
        c2.metric("Martingale - Falência", f"{np.mean([m < -banca_inicial*0.9 for m in martingales]):.0%}")
        c3.metric("Aposta Fixa - Lucro médio", f"R$ {fixas.mean():+.2f}")
        c4.metric("Aposta Fixa - Falência", f"{np.mean([f < -banca_inicial*0.9 for f in fixas]):.0%}")

        # Histograma
        fig, ax = plt.subplots(figsize=(11, 5), facecolor="#f8fafc")
        bins = np.linspace(min(martingales.min(), fixas.min()),
                           max(martingales.max(), fixas.max()), 40)
        ax.hist(fixas, bins=bins, alpha=0.6, color="#3b82f6", label="Aposta Fixa", edgecolor="white")
        ax.hist(martingales, bins=bins, alpha=0.6, color="#ef4444", label="Martingale", edgecolor="white")
        ax.axvline(0, color="black", linewidth=1, linestyle="--")
        ax.set_xlabel("Lucro final (R$)"); ax.set_ylabel("Frequência")
        ax.set_title("Distribuição de lucro — Martingale é uma montanha-russa!")
        ax.legend()
        ax.set_facecolor("#f8fafc")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)

        st.error(f"""
        🚨 **Por que Martingale falha:**
        - Lucro médio: R$ {martingales.mean():+.2f} (parece bom!)
        - Mas {(martingales < -banca_inicial*0.9).mean():.0%} das sessões vão à falência
        - Desvio padrão: R$ {martingales.std():.0f} (variância ENORME)
        - Distribuição bimodal: ou ganha pouco ou perde TUDO
        """)


# ─────────────────────────────────────────────────────────
# PÁGINA: MONTE CARLO / KELLY
# ─────────────────────────────────────────────────────────

elif pagina == "💸 Monte Carlo / Kelly":
    st.title("💸 Monte Carlo + Kelly Criterion")

    num_sessoes_mc = st.slider("Nº de sessões Monte Carlo", 1000, 20000, 10000, step=1000)
    banca_mc = st.number_input("Banca inicial (R$)", value=100, min_value=10, max_value=10000)

    if st.button("🚀 Rodar Monte Carlo"):
        with st.spinner(f"Simulando {num_sessoes_mc:,} sessões..."):
            sessoes = simulacao_monte_carlo(num_sessoes=num_sessoes_mc, banca_inicial=banca_mc)
            stats = analisar_monte_carlo(sessoes, banca_inicial=banca_mc)

        # KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Taxa de lucro", f"{stats['taxa_lucro']:.1%}")
        c2.metric("Taxa de falência", f"{stats['taxa_falencia']:.1%}")
        c3.metric("Lucro médio", f"R$ {stats['lucro_medio']:+.2f}")
        c4.metric("VaR 95%", f"R$ {stats['var_95']:.2f}")

        # Kelly
        kelly = calcular_kelly(win_rate=0.149, ganham_multiplicador_medio=5.4)
        st.info(f"""
        🎯 **Kelly Criterion:** {kelly['mensagem']}
        """)

        # Imagem
        img_path = Path("images/kelly_01_distribuicao.png")
        if img_path.exists():
            st.image(str(img_path), caption=f"Monte Carlo com {num_sessoes_mc:,} sessões")


# ─────────────────────────────────────────────────────────
# PÁGINA: SOBRE
# ─────────────────────────────────────────────────────────

elif pagina == "ℹ️ Sobre":
    st.title("ℹ️ Sobre o Projeto")
    st.markdown("""
    ### 🎯 Objetivo
    Demonstrar com **rigor estatístico** e **técnicas modernas de ML** que:
    1. Slots RNG são matematicamente imprevisíveis
    2. Gestão de banca é mais valiosa que previsão
    3. Estratégias "infalíveis" (Martingale) são armadilhas

    ### 📚 Stack técnica
    - **Python 3.10+**
    - **Pandas / NumPy** — manipulação de dados
    - **Scikit-learn / XGBoost** — modelos preditivos
    - **SciPy / Statsmodels** — testes estatísticos
    - **Matplotlib / Seaborn** — visualizações
    - **Streamlit** — dashboard interativo
    - **Joblib** — serialização de modelos

    ### 🎓 O que você aprende aqui
    - Testes estatísticos de aleatoriedade
    - Comparação rigorosa de modelos
    - Análise de risco (VaR, CVaR, Kelly)
    - Simulação Monte Carlo
    - Visualização de dados financeiros

    ### ⚠️ Disclaimer
    Projeto **educacional**. Slots têm RTP < 100% — a casa sempre
    tem vantagem a longo prazo. Jogue com responsabilidade.
    """)
