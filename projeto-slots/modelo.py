"""
modelo.py — Treinamento e comparação de modelos preditivos.
============================================================
Mudanças importantes em relação ao Passo 4 do tutorial:

1. SPLIT TEMPORAL (não aleatório!)
   → Em séries temporais, split aleatório causa vazamento de dados.
   → Aqui: treino = primeiras 80% jogadas, teste = últimas 20%.

2. ENGENHARIA DE FEATURES RICA
   → Usa TODAS as colunas do dataset (ganho, lucro, saldo, hora).
   → Extrai hora do dia, dia da semana, médias móveis, volatilidade.

3. COMPARAÇÃO DE MÚLTIPLOS MODELOS
   → Baseline "sempre perde"  (chute mais simples possível)
   → Logistic Regression       (linear, interpretável)
   → Random Forest            (não-linear, robusto)
   → XGBoost / GradientBoosting (se disponível)

4. SALVA O MELHOR MODELO COM JOBLIB
   → Pronto para uso futuro sem retreinar.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler


# Tenta importar XGBoost; cai para GradientBoosting se não tiver
try:
    from xgboost import XGBClassifier
    TEM_XGBOOST = True
except ImportError:
    TEM_XGBOOST = False


# ─────────────────────────────────────────────────────────
# ENGENHARIA DE FEATURES
# ─────────────────────────────────────────────────────────

def engenharia_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria features avançadas a partir do histórico."""
    df = df.copy()

    # Features temporais
    if "hora" in df.columns and df["hora"].notna().any():
        ts = pd.to_datetime(df["hora"])
        df["hora_dia"] = ts.dt.hour
        df["dia_semana"] = ts.dt.dayofweek
        df["minuto_dia"] = ts.dt.hour * 60 + ts.dt.minute

    # Médias e volatilidade (com shift pra não usar linha atual)
    df["media_apostas_10"] = df["aposta"].rolling(10).mean().shift(1)
    df["media_apostas_30"] = df["aposta"].rolling(30).mean().shift(1)
    df["volatilidade_lucro_10"] = df["lucro"].rolling(10).std().shift(1)

    # Saldo normalizado (em relação ao saldo inicial)
    df["saldo_normalizado"] = df["saldo_acumulado"] / (df["aposta"].rolling(50).mean().shift(1).abs() + 1)

    # Sequência de perdas/ganhos
    df["sequencia_perdas"] = (
        (df["venceu"] == 0).astype(int)
        .groupby((df["venceu"] != df["venceu"].shift()).cumsum())
        .cumsum().shift(1).fillna(0)
    )
    df["sequencia_ganhos"] = (
        (df["venceu"] == 1).astype(int)
        .groupby((df["venceu"] != df["venceu"].shift()).cumsum())
        .cumsum().shift(1).fillna(0)
    )

    # Tendência do saldo
    df["tendencia_saldo"] = (df["saldo_acumulado"] - df["saldo_acumulado"].shift(5)).shift(1)

    return df


FEATURES = [
    "aposta", "hora_dia", "dia_semana", "minuto_dia",
    "media_apostas_10", "media_apostas_30",
    "volatilidade_lucro_10", "saldo_normalizado",
    "sequencia_perdas", "sequencia_ganhos", "tendencia_saldo",
]


# ─────────────────────────────────────────────────────────
# SPLIT TEMPORAL
# ─────────────────────────────────────────────────────────

def split_temporal(df: pd.DataFrame, target: str = "venceu", test_size: float = 0.2):
    """
    Split CORRETO para séries temporais:
      treino = primeiras N*(1-test_size) linhas
      teste  = últimas N*test_size linhas
    """
    df = df.dropna(subset=FEATURES + [target]).reset_index(drop=True)
    corte = int(len(df) * (1 - test_size))

    X_train = df.loc[:corte - 1, FEATURES]
    X_test = df.loc[corte:, FEATURES]
    y_train = df.loc[:corte - 1, target]
    y_test = df.loc[corte:, target]

    return X_train, X_test, y_train, y_test, corte


# ─────────────────────────────────────────────────────────
# MODELOS
# ─────────────────────────────────────────────────────────

def construir_modelos() -> dict:
    """Dicionário nome → modelo."""
    modelos = {
        "Baseline (sempre perde)": _BaselineSemprePerde(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
    }
    if TEM_XGBOOST:
        modelos["XGBoost"] = XGBClassifier(
            n_estimators=200, random_state=42, n_jobs=-1,
            eval_metric="logloss", verbosity=0,
        )
    return modelos


class _BaselineSemprePerde:
    """Chuta sempre 'perdeu' — referência mínima."""
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X), dtype=int)
    def predict_proba(self, X):
        return np.column_stack([np.ones(len(X)), np.zeros(len(X))])


# ─────────────────────────────────────────────────────────
# AVALIAÇÃO E COMPARAÇÃO
# ─────────────────────────────────────────────────────────

def avaliar_modelo(nome, modelo, X_train, X_test, y_train, y_test) -> dict:
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)

    metricas = {
        "modelo": nome,
        "accuracy": accuracy_score(y_test, pred),
        "f1_ganhou": f1_score(y_test, pred, pos_label=1, zero_division=0),
        "f1_perdeu": f1_score(y_test, pred, pos_label=0, zero_division=0),
    }

    # AUC se o modelo tem predict_proba
    try:
        proba = modelo.predict_proba(X_test)[:, 1]
        metricas["roc_auc"] = roc_auc_score(y_test, proba)
    except Exception:
        metricas["roc_auc"] = None

    return metricas, pred, modelo


def comparar_modelos(df: pd.DataFrame, pasta_saida: str | Path = "images",
                     pasta_modelos: str | Path = "models") -> pd.DataFrame:
    """Roda todos os modelos, compara e salva o melhor."""

    pasta_img = Path(pasta_saida); pasta_img.mkdir(parents=True, exist_ok=True)
    pasta_mod = Path(pasta_modelos); pasta_mod.mkdir(parents=True, exist_ok=True)

    df_feat = engenharia_features(df)
    X_train, X_test, y_train, y_test, corte = split_temporal(df_feat)

    print(f"\n⏱️  Split temporal: treino={len(X_train):,}  teste={len(X_test):,}")
    print(f"    Corte na jogada #{corte:,}")

    # Normalização para modelos lineares (LR em particular)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    resultados = []
    melhor = {"score": -999, "nome": None, "modelo": None, "pred": None}

    for nome, modelo in construir_modelos().items():
        # usa dados normalizados para LR; originais pros outros
        Xtr, Xte = (X_train_s, X_test_s) if "Logistic" in nome else (X_train, X_test)
        metricas, pred, modelo_fit = avaliar_modelo(
            nome, modelo, Xtr, Xte, y_train, y_test
        )
        resultados.append(metricas)

        # Baseline NÃO conta como "melhor modelo" pra salvar
        is_baseline = "Baseline" in nome
        print(f"\n🔹 {nome}")
        print(f"   Accuracy: {metricas['accuracy']:.2%}  |  "
              f"F1(Ganhou): {metricas['f1_ganhou']:.3f}  |  "
              f"AUC: {metricas['roc_auc']:.3f}" if metricas["roc_auc"] else "   (sem AUC)")

        # Score combina F1 da classe minoritária com AUC (desempate)
        auc = metricas["roc_auc"] or 0.0
        score = metricas["f1_ganhou"] * 10 + auc
        if not is_baseline and score > melhor["score"]:
            melhor.update({"score": score, "f1_ganhou": metricas["f1_ganhou"],
                           "nome": nome, "modelo": modelo_fit, "pred": pred})

    tabela = pd.DataFrame(resultados).sort_values("f1_ganhou", ascending=False)
    print("\n\n📊 RANKING DE MODELOS")
    print("=" * 70)
    print(tabela.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Salva o melhor modelo
    if melhor["nome"] and "Baseline" not in melhor["nome"]:
        import joblib
        caminho = pasta_mod / "melhor_modelo.joblib"
        joblib.dump({"modelo": melhor["modelo"], "scaler": scaler,
                     "features": FEATURES, "corte": corte},
                    caminho)
        print(f"\n💾 Melhor modelo salvo em: {caminho}")
        # Salva a scaler tb (sem o modelo) pra uso com LR
        joblib.dump(scaler, pasta_mod / "scaler.joblib")
        print(f"💾 Scaler salvo em: {pasta_mod / 'scaler.joblib'}")

    # Gráfico: barra de comparação
    _grafico_comparacao(tabela, pasta_img / "modelo_01_comparacao.png")

    # Matriz de confusão do melhor modelo
    cm = confusion_matrix(y_test, melhor["pred"])
    _grafico_matriz_confusao(cm, melhor["nome"],
                             melhor["f1_ganhou"], pasta_img / "modelo_02_matriz_melhor.png")

    return tabela


def _grafico_comparacao(tabela: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#f8fafc")
    cores = ["#10b981" if "Baseline" in m else "#3b82f6" for m in tabela["modelo"]]
    bars = ax.barh(tabela["modelo"], tabela["f1_ganhou"], color=cores, edgecolor="white")
    for b, v in zip(bars, tabela["f1_ganhou"]):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", fontweight="bold")
    ax.set_xlim(0, max(tabela["f1_ganhou"]) * 1.2)
    ax.set_xlabel("F1-Score (classe 'Ganhou')")
    ax.set_title("Comparação de modelos — quanto maior, melhor",
                 fontsize=13, fontweight="bold", pad=12)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


def _grafico_matriz_confusao(cm, nome, f1, path):
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#f8fafc")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Previu: Perdeu", "Previu: Ganhou"])
    ax.set_yticklabels(["Real: Perdeu", "Real: Ganhou"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    fontsize=18, fontweight="bold", color=color)
    ax.set_title(f"Matriz de confusão — {nome}\n(F1-Ganhou: {f1:.3f})",
                 fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


# ─────────────────────────────────────────────────────────
# PREDIÇÃO PONTO-A-PONTO (uso futuro)
# ─────────────────────────────────────────────────────────

def prever_proxima(estado_jogo: dict, caminho_modelo: str = "models/melhor_modelo.joblib") -> dict:
    """
    Recebe um estado de jogo (dict com as features) e retorna predição + probabilidade.
    Exemplo de estado_jogo:
        {
            "aposta": 5.0,
            "hora_dia": 14, "dia_semana": 2, "minuto_dia": 840,
            "media_apostas_10": 4.5, "media_apostas_30": 4.8,
            "volatilidade_lucro_10": 12.3, "saldo_normalizado": -3.2,
            "sequencia_perdas": 2, "sequencia_ganhos": 0,
            "tendencia_saldo": -15.0,
        }
    """
    import joblib
    bundle = joblib.load(caminho_modelo)
    modelo = bundle["modelo"]
    features = bundle["features"]
    scaler = bundle.get("scaler")

    x = np.array([[estado_jogo[f] for f in features]])
    if scaler is not None and "Logistic" in type(modelo).__name__:
        x = scaler.transform(x)

    proba = modelo.predict_proba(x)[0]
    pred = int(modelo.predict(x)[0])
    return {"previsao": "Ganhou" if pred == 1 else "Perdeu",
            "prob_perde": float(proba[0]),
            "prob_ganhou": float(proba[1])}


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    comparar_modelos(df)
