"""
eda.py — Análise Exploratória de Dados (EDA).
==============================================
Gera gráficos e estatísticas descritivas do histórico de slots.
Antes de qualquer modelo, é FUNDAMENTAL entender os dados.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Cores padrão do projeto
CORES = {
    "venceu": "#10b981", "perdeu": "#ef4444",
    "primary": "#3b82f6", "secondary": "#8b5cf6",
    "accent": "#ec4899", "bg": "#f8fafc",
    "text": "#1e293b", "grid": "#cbd5e1",
}


def _estilizar(ax, titulo: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(titulo, fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=CORES["text"])
    if ylabel:
        ax.set_ylabel(ylabel, color=CORES["text"])
    ax.grid(alpha=0.3, color=CORES["grid"])
    ax.set_facecolor(CORES["bg"])


def estatisticas_descritivas(df: pd.DataFrame) -> dict:
    """Estatísticas-chave do dataset."""
    vitorias = df[df["venceu"] == 1]
    return {
        "total_jogadas": len(df),
        "taxa_vitoria": df["venceu"].mean(),
        "rtp_real": df["ganho"].sum() / df["aposta"].sum(),
        "aposta_media": df["aposta"].mean(),
        "ganho_medio_quando_vence": vitorias["ganho"].mean() if len(vitorias) else 0,
        "maior_ganho": df["ganho"].max(),
        "maior_perda": df["lucro"].min(),
        "saldo_final": df["saldo_acumulado"].iloc[-1],
        "drawdown_maximo": df["saldo_acumulado"].cummax().sub(df["saldo_acumulado"]).max(),
        "volatilidade_lucro": df["lucro"].std(),
    }


def grafico_distribuicao_apostas(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=CORES["bg"])

    # Apostas por valor
    contagem = df["aposta"].value_counts().sort_index()
    axes[0].bar(contagem.index.astype(str), contagem.values,
                color=CORES["primary"], edgecolor="white")
    for i, (k, v) in enumerate(contagem.items()):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")
    _estilizar(axes[0], "Distribuição de apostas por valor", "Aposta (R$)", "Qtd")

    # Vitórias vs Derrotas
    cnts = df["venceu"].value_counts()
    axes[1].pie([cnts.get(0, 0), cnts.get(1, 0)],
                labels=[f"Perdeu\n{cnts.get(0, 0):,}", f"Ganhou\n{cnts.get(1, 0):,}"],
                colors=[CORES["perdeu"], CORES["venceu"]],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2},
                textprops={"fontweight": "bold", "fontsize": 11})
    axes[1].set_title("Proporção vitória vs derrota", fontsize=13,
                      fontweight="bold", color=CORES["text"])
    axes[1].set_facecolor(CORES["bg"])

    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def grafico_saldo_temporal(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=CORES["bg"])

    ax.plot(df["id_jogada"], df["saldo_acumulado"],
            color=CORES["primary"], linewidth=1.2, alpha=0.8, label="Saldo")
    ax.fill_between(df["id_jogada"], df["saldo_acumulado"],
                    where=(df["saldo_acumulado"] >= 0),
                    color=CORES["venceu"], alpha=0.15)
    ax.fill_between(df["id_jogada"], df["saldo_acumulado"],
                    where=(df["saldo_acumulado"] < 0),
                    color=CORES["perdeu"], alpha=0.15)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_facecolor(CORES["bg"])
    ax.set_title("Evolução do saldo acumulado ao longo das jogadas",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    ax.set_xlabel("Jogada #"); ax.set_ylabel("Saldo (R$)")
    ax.grid(alpha=0.3, color=CORES["grid"])
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def grafico_heatmap_horario(df: pd.DataFrame, path: Path):
    """Vitórias por hora do dia e dia da semana."""
    if "hora" not in df.columns or df["hora"].isna().all():
        return False

    tmp = df.copy()
    tmp["hora_dia"] = pd.to_datetime(tmp["hora"]).dt.hour
    tmp["dia_semana"] = pd.to_datetime(tmp["hora"]).dt.dayofweek
    nomes_dia = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sab", "Dom"]

    pivot = tmp.pivot_table(values="venceu", index="dia_semana",
                            columns="hora_dia", aggfunc="mean") * 100

    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=CORES["bg"])
    sns.heatmap(pivot, cmap="RdYlGn", center=tmp["venceu"].mean() * 100,
                annot=True, fmt=".1f", cbar_kws={"label": "% Vitória"},
                linewidths=0.5, ax=ax)
    ax.set_title("Taxa de vitória por dia da semana × hora do dia (%)",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    ax.set_yticklabels([nomes_dia[i] for i in pivot.index], rotation=0)
    ax.set_xlabel("Hora do dia"); ax.set_ylabel("Dia da semana")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)
    return True


def grafico_distribuicao_multiplicadores(df: pd.DataFrame, path: Path):
    """Distribuição dos multiplicadores quando ganha."""
    vitorias = df[df["venceu"] == 1].copy()
    if vitorias.empty:
        return
    vitorias["mult"] = vitorias["ganho"] / vitorias["aposta"]

    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=CORES["bg"])
    cnts = vitorias["mult"].value_counts().sort_index()
    bars = ax.bar(cnts.index.astype(str), cnts.values,
                  color=CORES["accent"], edgecolor="white")
    for b, v in zip(bars, cnts.values):
        pct = v / len(vitorias) * 100
        ax.text(b.get_x() + b.get_width() / 2, v + 2,
                f"{v}\n({pct:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    _estilizar(ax, "Multiplicadores nas vitórias (apenas quando ganhou)",
               "Multiplicador", "Frequência")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def grafico_drawdown(df: pd.DataFrame, path: Path):
    """Maior perda consecutiva a partir de um pico."""
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=CORES["bg"])
    pico = df["saldo_acumulado"].cummax()
    drawdown = pico - df["saldo_acumulado"]
    ax.fill_between(df["id_jogada"], 0, drawdown,
                    color=CORES["perdeu"], alpha=0.6, label="Drawdown")
    ax.plot(df["id_jogada"], drawdown, color="darkred", linewidth=1)
    ax.set_facecolor(CORES["bg"])
    ax.set_title("Drawdown ao longo do tempo (perda a partir do último pico)",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    ax.set_xlabel("Jogada #"); ax.set_ylabel("Drawdown (R$)")
    ax.grid(alpha=0.3, color=CORES["grid"])
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def grafico_correlacao(df: pd.DataFrame, path: Path):
    """Matriz de correlação entre variáveis numéricas."""
    cols_numericas = ["aposta", "ganho", "lucro", "saldo_acumulado", "venceu"]
    fig, ax = plt.subplots(figsize=(8, 6.5), facecolor=CORES["bg"])
    corr = df[cols_numericas].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Correlação"})
    ax.set_title("Matriz de correlação entre variáveis",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def analise_exploratoria(df: pd.DataFrame, pasta_saida: str | Path = "images"):
    """
    Roda a EDA completa: estatísticas + 6 gráficos.
    Retorna dicionário com as estatísticas-chave.
    """
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)

    stats = estatisticas_descritivas(df)

    grafico_distribuicao_apostas(df, pasta / "eda_01_distribuicoes.png")
    grafico_saldo_temporal(df, pasta / "eda_02_saldo_temporal.png")
    grafico_distribuicao_multiplicadores(df, pasta / "eda_03_multiplicadores.png")
    grafico_drawdown(df, pasta / "eda_04_drawdown.png")
    grafico_correlacao(df, pasta / "eda_05_correlacao.png")
    if not grafico_heatmap_horario(df, pasta / "eda_06_heatmap_horario.png"):
        print("⚠️  Heatmap horário pulado (sem coluna 'hora' válida)")

    print("\n📊 ESTATÍSTICAS DESCRITIVAS")
    print("=" * 50)
    for k, v in stats.items():
        if isinstance(v, float):
            if "taxa" in k or "rtp" in k:
                print(f"  {k:30s}: {v:.2%}")
            else:
                print(f"  {k:30s}: {v:.2f}")
        else:
            print(f"  {k:30s}: {v:,}")

    return stats


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    stats = analise_exploratoria(df)
