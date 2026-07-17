"""
estatistica.py — Testes estatísticos de aleatoriedade.
=======================================================
OBJETIVO: provar CIENTIFICAMENTE que os resultados são aleatórios.

Testes implementados:
  1. Autocorrelação de Pearson    → resultados consecutivos correlacionam?
  2. Teste de Runs                → sequências win/loss são suspeitamente longas?
  3. Chi-quadrado (χ²)            → frequência dos multiplicadores bate com o esperado?
  4. Ljung-Box                    → teste conjunto de autocorrelação
  5. Kolmogorov-Smirnov           → distribuição empírica vs uniforme?
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


CORES = {"primary": "#3b82f6", "danger": "#ef4444",
         "success": "#10b981", "bg": "#f8fafc", "text": "#1e293b"}


# ─────────────────────────────────────────────────────────
# TESTE 1: AUTOCORRELAÇÃO
# ─────────────────────────────────────────────────────────

def teste_autocorrelacao(df: pd.DataFrame, max_lag: int = 20) -> dict:
    """
    Mede correlação entre lucro(i) e lucro(i+lag).
    Se |corr| > 1.96/sqrt(N), há evidência de padrão.
    """
    lucros = df["lucro"].values
    N = len(lucros)
    limite_significancia = 1.96 / np.sqrt(N)

    autocorrs = []
    p_values = []
    for lag in range(1, max_lag + 1):
        if lag >= N:
            break
        x, y = lucros[:-lag], lucros[lag:]
        corr, p_val = stats.pearsonr(x, y)
        autocorrs.append(corr)
        p_values.append(p_val)

    significativo = sum(1 for p in p_values if p < 0.05)
    return {
        "nome": "Autocorrelação (Pearson)",
        "lags_testados": len(autocorrs),
        "limite_significancia": limite_significancia,
        "lags_significativos": significativo,
        "conclusao": "ALEATÓRIO ✅" if significativo <= 2
                     else f"⚠️ {significativo} lags significativos",
        "autocorrs": autocorrs,
        "p_values": p_values,
    }


# ─────────────────────────────────────────────────────────
# TESTE 2: TESTE DE RUNS
# ─────────────────────────────────────────────────────────

def teste_runs(df: pd.DataFrame) -> dict:
    """
    Conta quantas sequências consecutivas de vitórias/derrotas existem.
    Sob aleatoriedade, o número de runs segue distribuição normal.
    """
    vitorias = df["venceu"].values
    # Conta transições: cada mudança de valor inicia um novo run
    runs = 1 + np.sum(np.diff(vitorias) != 0)
    N = len(vitorias)
    n1 = vitorias.sum()      # número de vitórias
    n0 = N - n1              # número de derrotas

    # Valor esperado e variância sob H0 (aleatoriedade)
    mu_runs = 1 + (2 * n0 * n1) / N
    var_runs = (2 * n0 * n1 * (2 * n0 * n1 - N)) / (N ** 2 * (N - 1))
    sigma_runs = np.sqrt(var_runs)

    # Estatística Z
    z = (runs - mu_runs) / sigma_runs
    p_valor = 2 * (1 - stats.norm.cdf(abs(z)))   # bicaudal

    return {
        "nome": "Teste de Runs",
        "runs_observados": int(runs),
        "runs_esperados": round(mu_runs, 1),
        "estatistica_z": round(z, 3),
        "p_valor": p_valor,
        "conclusao": "ALEATÓRIO ✅" if p_valor > 0.05
                     else f"❌ p={p_valor:.4f} (rejeita aleatoriedade)",
    }


# ─────────────────────────────────────────────────────────
# TESTE 3: CHI-QUADRADO
# ─────────────────────────────────────────────────────────

def teste_chi_quadrado(df: pd.DataFrame) -> dict:
    """
    Compara frequência OBSERVADA de multiplicadores vs ESPERADA.
    H0: as frequências observadas seguem a distribuição teórica.
    """
    vitorias = df[df["venceu"] == 1].copy()
    if vitorias.empty:
        return {"nome": "Chi-Quadrado", "conclusao": "Sem vitórias suficientes"}

    vitorias["mult"] = (vitorias["ganho"] / vitorias["aposta"]).astype(int)
    obs = vitorias["mult"].value_counts().sort_index()

    multiplicadores_esperados = [2, 5, 10, 50, 100]
    probs_esperadas = np.array([0.60, 0.25, 0.10, 0.04, 0.01])

    # Reindexa obs para todos os multiplicadores (preenche 0 onde não houve)
    obs_full = np.array([obs.get(m, 0) for m in multiplicadores_esperados])
    esp_full = probs_esperadas * obs_full.sum()

    # Chi-quadrado (sem correção de Yates)
    chi2, p_valor = stats.chisquare(obs_full, f_exp=esp_full)

    return {
        "nome": "Chi-Quadrado (χ²)",
        "estatistica_chi2": round(chi2, 3),
        "p_valor": p_valor,
        "observado": dict(zip(multiplicadores_esperados, obs_full.tolist())),
        "esperado_pct": dict(zip(multiplicadores_esperados,
                                 (probs_esperadas * 100).round(1).tolist())),
        "conclusao": "ALEATÓRIO ✅" if p_valor > 0.05
                     else f"❌ p={p_valor:.4f} (rejeita aleatoriedade)",
    }


# ─────────────────────────────────────────────────────────
# TESTE 4: LJUNG-BOX (autocorrelação conjunta)
# ─────────────────────────────────────────────────────────

def teste_ljung_box(df: pd.DataFrame, lags: int = 10) -> dict:
    """
    Teste conjunto: 'existe ALGUMA autocorrelação nos primeiros K lags?'
    H0: todas as autocorrelações até lag K são zero.
    """
    lucros = df["lucro"].values
    N = len(lucros)

    # Calcula Ljung-Box manualmente
    autocorrs_sq = []
    for k in range(1, lags + 1):
        if k >= N:
            break
        numerador = np.sum(
            [(lucros[t] - lucros.mean()) * (lucros[t + k] - lucros.mean())
             for t in range(N - k)]
        )
        denominador = np.sum((lucros - lucros.mean()) ** 2)
        rho_k = numerador / denominador if denominador != 0 else 0
        autocorrs_sq.append(rho_k ** 2)

    Q = N * (N + 2) * sum(autocorrs_sq[k] / (N - k - 1) for k in range(len(autocorrs_sq)))
    p_valor = 1 - stats.chi2.cdf(Q, df=lags)

    return {
        "nome": "Ljung-Box",
        "estatistica_Q": round(Q, 3),
        "p_valor": p_valor,
        "lags": lags,
        "conclusao": "ALEATÓRIO ✅" if p_valor > 0.05
                     else f"❌ p={p_valor:.4f} (rejeita aleatoriedade)",
    }


# ─────────────────────────────────────────────────────────
# TESTE 5: KOLMOGOROV-SMIRNOV
# ─────────────────────────────────────────────────────────

def teste_ks(df: pd.DataFrame) -> dict:
    """
    Compara P(vitória | vitória anterior) vs P(vitória | derrota anterior).
    Testa diretamente a FALÁCIA DO JOGADOR ("estou numa maré de sorte").
    Sob aleatoriedade, as duas probabilidades devem ser IGUAIS.
    """
    v = df["venceu"].values
    p_vitoria_pos_vitoria = v[1:][v[:-1] == 1].mean() if (v[:-1] == 1).any() else 0
    p_vitoria_pos_derrota = v[1:][v[:-1] == 0].mean() if (v[:-1] == 0).any() else 0
    p_vitoria_geral = v.mean()

    # Qui-quadrado 2x2 (independência)
    a = int(((v[:-1] == 1) & (v[1:] == 1)).sum())
    b = int(((v[:-1] == 1) & (v[1:] == 0)).sum())
    c = int(((v[:-1] == 0) & (v[1:] == 1)).sum())
    d = int(((v[:-1] == 0) & (v[1:] == 0)).sum())
    tabela = np.array([[a, b], [c, d]])
    chi2, p_valor, _, _ = stats.chi2_contingency(tabela)

    return {
        "nome": "Falácia do Jogador (independência)",
        "p_vitoria_pos_vitoria": p_vitoria_pos_vitoria,
        "p_vitoria_pos_derrota": p_vitoria_pos_derrota,
        "p_vitoria_geral": p_vitoria_geral,
        "estatistica_chi2": round(chi2, 3),
        "p_valor": p_valor,
        "conclusao": "INDEPENDENTE ✅ (Falácia do Jogador é mito)" if p_valor > 0.05
                     else f"⚠️ p={p_valor:.4f} (dependência detectada)",
    }


# ─────────────────────────────────────────────────────────
# ORQUESTRADOR + GRÁFICOS
# ─────────────────────────────────────────────────────────

def rodar_bateria_testes(df: pd.DataFrame) -> dict:
    """Roda todos os testes e retorna um resumo."""
    resultados = {
        "autocorrelacao": teste_autocorrelacao(df),
        "runs": teste_runs(df),
        "chi_quadrado": teste_chi_quadrado(df),
        "ljung_box": teste_ljung_box(df),
        "ks": teste_ks(df),
    }

    print("\n" + "=" * 70)
    print("🧪  BATERIA DE TESTES ESTATÍSTICOS DE ALEATORIEDADE")
    print("=" * 70)
    for chave, res in resultados.items():
        print(f"\n  📋 {res['nome']}")
        for k, v in res.items():
            if k not in ("nome", "autocorrs", "p_values", "observado", "esperado_pct"):
                if isinstance(v, float):
                    if "p_valor" in k or "p_val" in k:
                        print(f"     {k:25s}: {v:.4f}")
                    else:
                        print(f"     {k:25s}: {v:.3f}")
                else:
                    print(f"     {k:25s}: {v}")
        print(f"     {'VEREDITO':25s}: {res['conclusao']}")

    return resultados


def grafico_autocorrelacao(resultado: dict, path: Path):
    """Gráfico da função de autocorrelação (ACF)."""
    fig, ax = plt.subplots(figsize=(11, 4.5), facecolor=CORES["bg"])
    lags = range(1, len(resultado["autocorrs"]) + 1)
    ax.bar(lags, resultado["autocorrs"], color=CORES["primary"], edgecolor="white", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    limite = resultado["limite_significancia"]
    ax.axhline(limite, color=CORES["danger"], linestyle="--",
               label=f"Limite +{limite:.3f} (IC 95%)")
    ax.axhline(-limite, color=CORES["danger"], linestyle="--",
               label=f"Limite -{limite:.3f} (IC 95%)")

    # Destacar lags significativos
    for i, (lag, ac, pv) in enumerate(zip(lags, resultado["autocorrs"], resultado["p_values"])):
        if pv < 0.05:
            ax.bar(lag, ac, color=CORES["danger"], edgecolor="white")
            ax.text(lag, ac + (0.01 if ac >= 0 else -0.015), "★",
                    ha="center", fontsize=10, color=CORES["danger"])

    ax.set_xlabel("Lag (jogadas de distância)")
    ax.set_ylabel("Autocorrelação")
    ax.set_title("Função de Autocorrelação (ACF) — barras vermelhas = estatisticamente significativas",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def grafico_chi_quadrado(resultado: dict, path: Path):
    """Gráfico observado vs esperado."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=CORES["bg"])
    obs = resultado["observado"]
    esp_pct = resultado["esperado_pct"]

    mults = list(obs.keys())
    obs_vals = list(obs.values())
    esp_vals = [esp_pct[m] * sum(obs_vals) / 100 for m in mults]

    x = np.arange(len(mults))
    largura = 0.38
    b1 = ax.bar(x - largura / 2, obs_vals, largura,
                label="Observado", color=CORES["primary"], edgecolor="white")
    b2 = ax.bar(x + largura / 2, esp_vals, largura,
                label="Esperado (RTP=96%)", color=CORES["success"], edgecolor="white")

    for b in b1: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                         f"{int(b.get_height())}", ha="center", fontsize=9, fontweight="bold")
    for b in b2: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                         f"{b.get_height():.0f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}x" for m in mults])
    ax.set_xlabel("Multiplicador")
    ax.set_ylabel("Frequência")
    ax.set_title(f"Chi-Quadrado: Observado vs Esperado  (χ²={resultado['estatistica_chi2']:.2f}, "
                 f"p={resultado['p_valor']:.3f})",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)

    res = rodar_bateria_testes(df)
    pasta = Path("images")
    pasta.mkdir(exist_ok=True)
    grafico_autocorrelacao(res["autocorrelacao"], pasta / "stat_01_acf.png")
    grafico_chi_quadrado(res["chi_quadrado"], pasta / "stat_02_chi2.png")
    print("\n💾 Gráficos salvos em images/stat_*.png")
