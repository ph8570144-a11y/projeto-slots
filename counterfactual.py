"""
counterfactual.py — Análise contrafactual: "e se eu tivesse parado em X?"
=======================================================================
Mostra quanto você TERIA GANHADO se tivesse parado em momentos diferentes.
É a análise mais poderosa pra entender gestão de banca.

Demonstra:
  1. O melhor momento de parar em uma sessão (pico de saldo)
  2. O "arrependimento": quanto você perdeu DEPOIS do pico
  3. Análise estatística: em quantas sessões o pico foi nos primeiros 25%?
  4. Recomendações práticas baseadas em dados
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def analise_counterfactual(df: pd.DataFrame, num_sessoes: int = 1000,
                           tamanho_jogadas: int = 200,
                           banca_inicial: float = 100.0,
                           pasta_saida: str | Path = "images") -> dict:
    """
    Simula várias sessões e calcula:
      - Pico de saldo em cada uma
      - Lucro se parasse no pico (counterfactual "perfeito")
      - Lucro real (se jogou tudo)
      - Diferença = "dinheiro deixado na mesa"
    """
    rng = np.random.default_rng(42)
    # Pega o array de ganhos como série fixa
    seq_ganhos = (df["ganho"] * (df["venceu"] == 1)).values

    print(f"\n🔮 Análise contrafactual: {num_sessoes} sessões, "
          f"{tamanho_jogadas} jogadas cada")

    resultados = []
    for i in range(num_sessoes):
        inicio = rng.integers(0, max(1, len(seq_ganhos) - tamanho_jogadas))
        trecho = seq_ganhos[inicio: inicio + tamanho_jogadas]
        saldos = banca_inicial + np.cumsum(np.where(trecho > 0, trecho - 1.0, -1.0))

        pico = saldos.max()
        idx_pico = saldos.argmax()
        lucro_real = saldos[-1] - banca_inicial
        lucro_perfeito = pico - banca_inicial   # se parasse no pico
        arrependimento = lucro_perfeito - lucro_real
        # Quando o pico aconteceu (em % do tempo)
        pos_pico_pct = (idx_pico / len(saldos)) * 100

        resultados.append({
            "pico": pico,
            "idx_pico": idx_pico,
            "pos_pico_pct": pos_pico_pct,
            "lucro_real": lucro_real,
            "lucro_perfeito": lucro_perfeito,
            "arrependimento": arrependimento,
            "trajetoria": saldos,
        })

    df_res = pd.DataFrame(resultados)

    stats = {
        "num_sessoes": num_sessoes,
        "pico_medio": df_res["pico"].mean(),
        "pico_mediano": df_res["pico"].median(),
        "pico_max": df_res["pico"].max(),
        "lucro_real_medio": df_res["lucro_real"].mean(),
        "lucro_perfeito_medio": df_res["lucro_perfeito"].mean(),
        "arrependimento_medio": df_res["arrependimento"].mean(),
        "pico_25pct_inicio": (df_res["pos_pico_pct"] <= 25).mean() * 100,
        "pico_50pct_inicio": (df_res["pos_pico_pct"] <= 50).mean() * 100,
    }

    print("\n" + "=" * 70)
    print("🔮  ANÁLISE CONTRAFACTUAL: 'E SE EU TIVESSE PARADO NO PICO?'")
    print("=" * 70)
    print(f"  {'Pico médio de saldo':<30} : R$ {stats['pico_medio']:+.2f}")
    print(f"  {'Pico mediano':<30} : R$ {stats['pico_mediano']:+.2f}")
    print(f"  {'Lucro REAL médio':<30} : R$ {stats['lucro_real_medio']:+.2f}")
    print(f"  {'Lucro CONTRAFACTUAL (parou no pico)':<30} : R$ {stats['lucro_perfeito_medio']:+.2f}")
    print(f"  {'💸 Arrependimento médio':<30} : R$ {stats['arrependimento_medio']:+.2f}")
    print(f"  {'🎯 Pico aconteceu nos primeiros 25%':<30} : {stats['pico_25pct_inicio']:.1f}%")
    print(f"  {'🎯 Pico aconteceu nos primeiros 50%':<30} : {stats['pico_50pct_inicio']:.1f}%")

    # Gráficos
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _grafico_trajetorias_com_picos(df_res, banca_inicial,
                                    pasta / "cf_01_trajetorias.png")
    _grafico_real_vs_contrafactual(df_res, pasta / "cf_02_real_vs_cf.png")
    _grafico_quando_pico_acontece(df_res, pasta / "cf_03_distribuicao_pico.png")

    return stats


def _grafico_trajetorias_com_picos(df_res, banca_inicial, path):
    """Mostra trajetórias com pico marcado."""
    fig, ax = plt.subplots(figsize=(13, 6), facecolor="#f8fafc")
    cores = ["#3b82f6", "#8b5cf6", "#ec4899", "#f59e0b", "#10b981"]

    for i in range(min(8, len(df_res))):
        traj = df_res.iloc[i]["trajetoria"]
        pico = traj.max()
        idx_pico = traj.argmax()
        cor = cores[i % len(cores)]
        ax.plot(traj, color=cor, linewidth=1, alpha=0.6)
        ax.scatter(idx_pico, pico, color=cor, s=80, zorder=5,
                   edgecolors="white", linewidth=1.5)
        ax.annotate(f"pico R${pico:.0f}",
                    xy=(idx_pico, pico), xytext=(5, 10),
                    textcoords="offset points",
                    fontsize=8, color=cor, fontweight="bold")

    ax.axhline(banca_inicial, color="black", linewidth=1, linestyle="--", alpha=0.6,
               label=f"Banca inicial (R${banca_inicial:.0f})")
    ax.set_xlabel("Jogadas")
    ax.set_ylabel("Saldo (R$)")
    ax.set_title("Trajetórias com PICO marcado — 'se eu tivesse parado aqui...'",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


def _grafico_real_vs_contrafactual(df_res, path):
    """Scatter plot: lucro real vs lucro se parasse no pico."""
    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#f8fafc")
    x = df_res["lucro_real"]
    y = df_res["lucro_perfeito"]

    ax.scatter(x, y, alpha=0.4, color="#3b82f6", s=20, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.6)
    ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.6)

    # Linha y=x (counterfactual = real)
    lim_min = min(x.min(), y.min()) - 5
    lim_max = max(x.max(), y.max()) + 5
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            color="#10b981", linestyle=":", linewidth=2,
            label="y = x (real = perfeito)")
    ax.fill_between([lim_min, 0], [0, 0], [lim_max, lim_max],
                    color="#10b981", alpha=0.1)
    ax.fill_between([0, lim_max], [0, 0], [lim_max, lim_max],
                    color="#ef4444", alpha=0.1, label="Zona de arrependimento")

    # Anotações
    media_real = x.mean()
    media_cf = y.mean()
    ax.annotate(f"Média real:\nR$ {media_real:+.1f}",
                xy=(media_real, lim_min * 0.7),
                color="#3b82f6", fontweight="bold", fontsize=10)
    ax.annotate(f"Média CF:\nR$ {media_cf:+.1f}",
                xy=(lim_min * 0.5, media_cf),
                color="#10b981", fontweight="bold", fontsize=10)
    ax.annotate(f"Arrependimento\nmédio:\nR$ {media_cf - media_real:+.1f}",
                xy=(0.6, 0.15), xycoords="axes fraction",
                color="#ef4444", fontweight="bold", fontsize=11,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ef4444"))

    ax.set_xlabel("Lucro REAL (R$) — jogou até o fim")
    ax.set_ylabel("Lucro CONTRAFACTUAL (R$) — parou no pico")
    ax.set_title("Real vs 'E se tivesse parado no pico?'\n"
                 f"Arrependimento médio: R$ {(y - x).mean():+.2f}",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


def _grafico_quando_pico_acontece(df_res, path):
    """Histograma de quando o pico aconteceu (em % das jogadas)."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor="#f8fafc")
    posicoes = df_res["pos_pico_pct"]
    ax.hist(posicoes, bins=20, color="#8b5cf6", alpha=0.7, edgecolor="white")
    ax.axvline(25, color="#f59e0b", linestyle="--", linewidth=2,
               label="Quartil 1 (25% do tempo)")
    ax.axvline(50, color="#10b981", linestyle="--", linewidth=2,
               label="Mediana (50% do tempo)")
    ax.axvline(75, color="#3b82f6", linestyle="--", linewidth=2,
               label="Quartil 3 (75%)")
    pct_25 = (posicoes <= 25).mean() * 100
    ax.text(12, ax.get_ylim()[1] * 0.9,
            f"{pct_25:.0f}% dos picos\nnos primeiros 25%",
            color="#f59e0b", fontweight="bold", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#f59e0b"))

    ax.set_xlabel("Posição do pico (% das jogadas decorridas)")
    ax.set_ylabel("Frequência")
    ax.set_title("Quando acontece o pico? — distribuição temporal",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    analise_counterfactual(df)
