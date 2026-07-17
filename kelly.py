"""
kelly.py — Kelly Criterion, VaR e Monte Carlo de larga escala.
==============================================================
Análise FINANCEIRA do jogo de slots:

  1. Kelly Criterion: quanto apostar (% da banca) se fosse vantajoso
  2. Value at Risk (VaR): pior cenário em X% das sessões
  3. Conditional VaR (CVaR): média dos piores cenários
  4. Monte Carlo com 10.000 sessões: estatística robusta
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CORES = {"primary": "#3b82f6", "danger": "#ef4444",
         "success": "#10b981", "warning": "#f59e0b", "bg": "#f8fafc"}


# ─────────────────────────────────────────────────────────
# KELLY CRITERION
# ─────────────────────────────────────────────────────────

def calcular_kelly(win_rate: float, ganham_multiplicador_medio: float) -> dict:
    """
    Fórmula de Kelly: f* = (bp - q) / b
      onde b = ganho líquido / perda (odds)
            p = probabilidade de vitória
            q = probabilidade de derrota (1-p)

    Para slots com RTP<100%, o Kelly é NEGATIVO → não aposte.
    """
    b = ganham_multiplicador_medio - 1   # odds líquido
    p = win_rate
    q = 1 - p

    if b <= 0:
        return {"f_kelly": None, "mensagem": "b ≤ 0: jogo impossível"}

    f_kelly = (b * p - q) / b

    return {
        "win_rate": p,
        "ganho_medio_ao_vencer": ganham_multiplicador_medio,
        "odds_liquido_b": b,
        "f_kelly": f_kelly,
        "mensagem": (
            f"Kelly = {f_kelly:+.2%} da banca por aposta"
            if f_kelly > 0
            else f"❌ Kelly NEGATIVO ({f_kelly:+.2%}): jogo tem EV negativo, "
                 f"não aposte nada matematicamente."
        ),
    }


# ─────────────────────────────────────────────────────────
# VALUE AT RISK (VaR) E CVaR
# ─────────────────────────────────────────────────────────

def calcular_var_cvar(lucros: np.ndarray, confianca: float = 0.95) -> dict:
    """
    VaR: perda máxima esperada em X% dos piores cenários.
    CVaR: média de perda nos piores X% dos cenários (pior que VaR).
    """
    alpha = 1 - confianca  # 5% para 95% de confiança
    var = -np.percentile(lucros, alpha * 100)   # negativo porque é perda

    # CVaR: média dos lucros abaixo do VaR
    piores = lucros[lucros <= -var]
    cvar = -piores.mean() if len(piores) > 0 else 0

    return {
        "confianca": confianca,
        "var": var,
        "cvar": cvar,
        "interpretacao_var": (
            f"Em {confianca:.0%} dos cenários, a perda NÃO excede R$ {var:.2f}. "
            f"Em {(1-confianca):.0%}, pode ser pior."
        ),
        "interpretacao_cvar": (
            f"Nos piores {(1-confianca):.0%} cenários, a perda média é R$ {cvar:.2f}."
        ),
    }


# ─────────────────────────────────────────────────────────
# MONTE CARLO DE LARGA ESCALA
# ─────────────────────────────────────────────────────────

def simulacao_monte_carlo(num_sessoes: int = 10000,
                          banca_inicial: float = 100.0,
                          num_jogadas: int = 200,
                          aposta_fixa: float = 1.0,
                          win_rate: float = 0.149,
                          ganho_medio_vitoria: float = 5.4) -> pd.DataFrame:
    """
    Roda Monte Carlo massivo. Retorna DataFrame com resultado de cada sessão.
    """
    rng = np.random.default_rng(42)
    resultados = []

    for _ in range(num_sessoes):
        banca = banca_inicial
        historico = [banca]
        falencia = False

        # Pré-gera todas as jogadas da sessão
        vitorias = rng.random(num_jogadas) < win_rate
        for vitoria in vitorias:
            if banca < aposta_fixa:
                falencia = True
                break
            if vitoria:
                banca += aposta_fixa * (rng.exponential(ganho_medio_vitoria) * 0.5)
            else:
                banca -= aposta_fixa
            historico.append(banca)

        resultados.append({
            "banca_final": banca,
            "lucro": banca - banca_inicial,
            "jogadas": len(historico) - 1,
            "falencia": falencia,
            "historico": historico,
        })

    return pd.DataFrame(resultados)


def analisar_monte_carlo(sessoes: pd.DataFrame, banca_inicial: float = 100.0,
                         pasta_saida: str | Path = "images") -> dict:
    """Analisa resultados do Monte Carlo e gera gráficos."""
    lucros = sessoes["lucro"].values

    stats = {
        "num_sessoes": len(sessoes),
        "taxa_lucro": (lucros > 0).mean(),
        "taxa_falencia": sessoes["falencia"].mean(),
        "lucro_medio": lucros.mean(),
        "lucro_mediano": np.median(lucros),
        "lucro_min": lucros.min(),
        "lucro_max": lucros.max(),
        "desvio_padrao": lucros.std(),
        "skewness": float(pd.Series(lucros).skew()),
        "kurtosis": float(pd.Series(lucros).kurtosis()),
    }

    # VaR e CVaR
    var_cvar = calcular_var_cvar(lucros, confianca=0.95)
    var_cvar_99 = calcular_var_cvar(lucros, confianca=0.99)
    stats.update({"var_95": var_cvar["var"],
                  "cvar_95": var_cvar["cvar"],
                  "var_99": var_cvar_99["var"],
                  "cvar_99": var_cvar_99["cvar"]})

    print("\n" + "=" * 70)
    print(f"🎰  MONTE CARLO — {stats['num_sessoes']:,} SESSÕES")
    print("=" * 70)
    print(f"  {'Sessões lucrativas':<28} : {stats['taxa_lucro']:.2%}")
    print(f"  {'Sessões com falência':<28} : {stats['taxa_falencia']:.2%}")
    print(f"  {'Lucro médio':<28} : R$ {stats['lucro_medio']:+.2f}")
    print(f"  {'Lucro mediano':<28} : R$ {stats['lucro_mediano']:+.2f}")
    print(f"  {'Lucro mínimo':<28} : R$ {stats['lucro_min']:+.2f}")
    print(f"  {'Lucro máximo':<28} : R$ {stats['lucro_max']:+.2f}")
    print(f"  {'Desvio padrão':<28} : R$ {stats['desvio_padrao']:.2f}")
    print(f"  {'Skewness':<28} : {stats['skewness']:+.3f}  (negativo = cauda longa de perdas)")
    print(f"  {'VaR 95%':<28} : R$ {stats['var_95']:.2f}  (perda máx em cenário normal)")
    print(f"  {'CVaR 95%':<28} : R$ {stats['cvar_95']:.2f}  (perda média nos piores 5%)")
    print(f"  {'VaR 99%':<28} : R$ {stats['var_99']:.2f}  (perda máx em cenário raro)")
    print(f"  {'CVaR 99%':<28} : R$ {stats['cvar_99']:.2f}  (perda média nos piores 1%)")

    # Kelly
    kelly = calcular_kelly(win_rate=0.149, ganham_multiplicador_medio=5.4)
    print("\n" + "─" * 70)
    print(f"  🎯 KELLY CRITERION:")
    print(f"     {kelly['mensagem']}")
    print(f"     Win rate: {kelly['win_rate']:.2%} | Odds líquido: {kelly['odds_liquido_b']:.2f}")

    # Gráficos
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _grafico_distribuicao_monte_carlo(sessoes, stats, pasta / "kelly_01_distribuicao.png")
    _grafico_curvas_sobrevivencia(sessoes, banca_inicial,
                                   pasta / "kelly_02_sobrevivencia.png")
    _grafico_var_cvar(lucros, pasta / "kelly_03_var.png")

    print("\n💾 3 gráficos salvos em images/kelly_*.png")
    return stats


def _grafico_distribuicao_monte_carlo(sessoes, stats, path):
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor=CORES["bg"])
    lucros = sessoes["lucro"].values
    ax.hist(lucros, bins=80, color=CORES["primary"], alpha=0.7, edgecolor="white")
    ax.axvline(0, color="black", linewidth=1.5, linestyle="--", label="Break-even")
    ax.axvline(stats["lucro_medio"], color=CORES["warning"], linestyle=":",
               linewidth=2, label=f"Média: R${stats['lucro_medio']:.1f}")
    ax.axvline(-stats["var_95"], color=CORES["danger"], linestyle="-",
               linewidth=2, label=f"VaR 95%: R${stats['var_95']:.1f}")

    # Anotações
    y_max = ax.get_ylim()[1]
    ax.annotate(f"{stats['taxa_lucro']:.1%} lucrativas",
                xy=(10, y_max * 0.9), color=CORES["success"], fontweight="bold")
    ax.annotate(f"{stats['taxa_falencia']:.1%} falência",
                xy=(-95, y_max * 0.9), color=CORES["danger"], fontweight="bold")

    ax.set_xlabel("Lucro final (R$)")
    ax.set_ylabel("Frequência (nº de sessões)")
    ax.set_title(f"Distribuição de lucro final — {stats['num_sessoes']:,} sessões de Monte Carlo\n"
                 f"Cauda longa de perdas (skewness={stats['skewness']:+.2f})",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_curvas_sobrevivencia(sessoes, banca_inicial, path):
    """Curvas de sobrevivência média + percentis."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=CORES["bg"])

    # Calcula curvas médias e percentis
    max_len = max(len(s["historico"]) for _, s in sessoes.iterrows())
    matriz = np.full((len(sessoes), max_len), banca_inicial)
    for i, s in enumerate(sessoes["historico"]):
        matriz[i, :len(s)] = s

    media = matriz.mean(axis=0)
    p5 = np.percentile(matriz, 5, axis=0)
    p25 = np.percentile(matriz, 25, axis=0)
    p75 = np.percentile(matriz, 75, axis=0)
    p95 = np.percentile(matriz, 95, axis=0)
    jogadas = np.arange(max_len)

    ax.plot(jogadas, media, color=CORES["primary"], linewidth=2.5,
            label="Mediano das sessões")
    ax.fill_between(jogadas, p25, p75, color=CORES["primary"], alpha=0.2,
                    label="50% das sessões (entre P25 e P75)")
    ax.fill_between(jogadas, p5, p95, color=CORES["primary"], alpha=0.1,
                    label="90% das sessões (entre P5 e P95)")
    ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.6)

    ax.set_xlabel("Jogadas")
    ax.set_ylabel("Banca (R$)")
    ax.set_title("Evolução da banca — Monte Carlo com 10.000 sessões\n"
                 "(mediano cai devagar, mas a cauda inferior vai a ZERO)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_var_cvar(lucros, path):
    """Histograma com marcações de VaR e CVaR."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=CORES["bg"])
    ax.hist(lucros, bins=80, color=CORES["primary"], alpha=0.5, edgecolor="white")

    var95 = -np.percentile(lucros, 5)
    var99 = -np.percentile(lucros, 1)
    cvar95 = -lucros[lucros <= -var95].mean()
    cvar99 = -lucros[lucros <= -var99].mean()

    # Destacar região de VaR
    ax.axvline(-var95, color=CORES["warning"], linestyle="--", linewidth=2,
               label=f"VaR 95% = R${var95:.1f}")
    ax.axvline(-var99, color=CORES["danger"], linestyle="--", linewidth=2,
               label=f"VaR 99% = R${var99:.1f}")
    ax.axvline(-cvar95, color=CORES["warning"], linestyle=":", linewidth=2,
               label=f"CVaR 95% = R${cvar95:.1f}")
    ax.axvline(-cvar99, color=CORES["danger"], linestyle=":", linewidth=2,
               label=f"CVaR 99% = R${cvar99:.1f}")

    ax.set_xlabel("Lucro final (R$)")
    ax.set_ylabel("Frequência")
    ax.set_title("Value at Risk (VaR) e Conditional VaR (CVaR)\n"
                 "Em 5% dos piores cenários, perda média = CVaR 95%",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)

    print("🎰 Iniciando Monte Carlo com 10.000 sessões...")
    sessoes = simulacao_monte_carlo(num_sessoes=10000, banca_inicial=100, num_jogadas=200)
    stats = analisar_monte_carlo(sessoes, banca_inicial=100)
