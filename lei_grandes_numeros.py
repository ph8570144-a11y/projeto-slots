"""
lei_grandes_numeros.py — Visualização da Lei dos Grandes Números.
=================================================================
Conforme N cresce, o RTP observado converge para o RTP teórico.
Demonstra visualmente que slots têm VANTAGEM DA CASA a longo prazo.

Gera:
  - Gráfico estático: RTP acumulado vs RTP teórico (96%)
  - Animação HTML: convergência em tempo real (via Plotly)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def grafico_convergencia_rtp(df: pd.DataFrame, rtp_teorico: float = 0.96,
                             pasta_saida: str | Path = "images"):
    """
    Mostra como o RTP ACUMULADO se aproxima do RTP teórico conforme N cresce.
    """
    ganho_acum = df["ganho"].cumsum()
    aposta_acum = df["aposta"].cumsum()
    rtp_acum = ganho_acum / aposta_acum
    rtp_teorico_pct = rtp_teorico * 100

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), facecolor="#f8fafc")

    # GRÁFICO 1: Convergência do RTP
    ax = axes[0]
    ax.plot(range(1, len(df) + 1), rtp_acum * 100,
            color="#3b82f6", linewidth=1.5, alpha=0.9, label="RTP acumulado")
    ax.axhline(rtp_teorico_pct, color="#10b981", linewidth=2.5,
               linestyle="--", label=f"RTP teórico = {rtp_teorico_pct:.0f}%")
    ax.axhline(100, color="#ef4444", linewidth=2.5, linestyle=":",
               label="Break-even (100%)")

    # Faixa de confiança (lei dos grandes números)
    # IC 95% aproximado: ±1.96 × √(p(1-p)/N)
    Ns = np.arange(1, len(df) + 1)
    margem = 1.96 * np.sqrt(rtp_teorico * (1 - rtp_teorico) / Ns) * 100
    ax.fill_between(Ns, rtp_teorico_pct - margem, rtp_teorico_pct + margem,
                    color="#10b981", alpha=0.15, label="IC 95% (LGN)")

    ax.set_xlabel("Número de jogadas (N)")
    ax.set_ylabel("RTP acumulado (%)")
    ax.set_title("Lei dos Grandes Números: o RTP converge para o teórico",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(rtp_teorico_pct - 15, max(105, rtp_acum.max() * 100 + 2))
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_facecolor("#f8fafc")

    # GRÁFICO 2: Zoom em diferentes N's
    ax2 = axes[1]
    pontos_zoom = [50, 200, 1000, 5000]
    pontos_zoom = [p for p in pontos_zoom if p <= len(df)]

    if len(pontos_zoom) >= 2:
        # Calcula RTP em pontos específicos
        rtps = [rtp_acum.iloc[p - 1] * 100 for p in pontos_zoom]
        bars = ax2.bar(range(len(pontos_zoom)), rtps,
                       color=["#3b82f6", "#8b5cf6", "#ec4899", "#f59e0b"],
                       edgecolor="white", width=0.6)
        ax2.axhline(rtp_teorico_pct, color="#10b981", linewidth=2, linestyle="--",
                    label=f"RTP teórico = {rtp_teorico_pct:.0f}%")
        ax2.axhline(100, color="#ef4444", linewidth=2, linestyle=":",
                    label="Break-even")
        for i, (b, n, rtp) in enumerate(zip(bars, pontos_zoom, rtps)):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                     f"{rtp:.1f}%", ha="center", fontweight="bold", fontsize=11)
        ax2.set_xticks(range(len(pontos_zoom)))
        ax2.set_xticklabels([f"N = {n}" for n in pontos_zoom])
        ax2.set_ylabel("RTP (%)")
        ax2.set_title("RTP observado em diferentes tamanhos de amostra",
                      fontsize=13, fontweight="bold", pad=12)
        ax2.legend(loc="upper right")
        ax2.grid(axis="y", alpha=0.3)
        ax2.set_facecolor("#f8fafc")
        ax2.set_ylim(rtp_teorico_pct - 8, max(110, max(rtps) + 5))

    plt.tight_layout()
    caminho = Path(pasta_saida) / "lei_01_convergencia.png"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=110, facecolor="#f8fafc")
    plt.close(fig)
    print(f"💾 Salvo: {caminho}")


def grafico_animado_convergencia(df: pd.DataFrame, rtp_teorico: float = 0.96,
                                 pasta_saida: str | Path = "images"):
    """
    Cria versão INTERATIVA em HTML usando Plotly.
    Permite fazer zoom, hover, toggle de traces.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("⚠️ plotly não instalado — pulando versão interativa")
        return None

    ganho_acum = df["ganho"].cumsum()
    aposta_acum = df["aposta"].cumsum()
    rtp_acum = (ganho_acum / aposta_acum) * 100
    Ns = np.arange(1, len(df) + 1)

    fig = go.Figure()

    # RTP acumulado
    fig.add_trace(go.Scatter(
        x=Ns, y=rtp_acum, mode="lines",
        name="RTP acumulado",
        line=dict(color="#3b82f6", width=2),
        hovertemplate="N=%{x}<br>RTP=%{y:.2f}%<extra></extra>",
    ))

    # RTP teórico
    fig.add_hline(y=rtp_teorico * 100, line=dict(color="#10b981", dash="dash", width=2),
                  annotation_text=f"RTP teórico = {rtp_teorico*100:.0f}%",
                  annotation_position="top right")

    fig.add_hline(y=100, line=dict(color="#ef4444", dash="dot", width=2),
                  annotation_text="Break-even", annotation_position="bottom right")

    # IC 95% da LGN
    margem = 1.96 * np.sqrt(rtp_teorico * (1 - rtp_teorico) / Ns) * 100
    fig.add_trace(go.Scatter(
        x=Ns, y=(rtp_teorico * 100) + margem,
        mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=Ns, y=(rtp_teorico * 100) - margem,
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(16, 185, 129, 0.15)",
        name="IC 95% (Lei dos Grandes Números)",
        hoverinfo="skip",
    ))

    fig.update_layout(
        title=dict(text="<b>Lei dos Grandes Números — versão interativa</b><br>"
                       "<sub>Passe o mouse para ver valores. Use scroll para zoom.</sub>",
                   x=0.5, xanchor="center"),
        xaxis_title="Número de jogadas (N)",
        yaxis_title="RTP acumulado (%)",
        template="plotly_white",
        hovermode="x unified",
        height=600,
    )

    caminho = Path(pasta_saida) / "lei_02_convergencia_interativa.html"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(caminho))
    print(f"💾 Salvo: {caminho}")
    return caminho


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    grafico_convergencia_rtp(df)
    grafico_animado_convergencia(df)
