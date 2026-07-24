"""
banca.py — Gestão de Banca (o verdadeiro valor do projeto).
============================================================
Os Passos 3-4 provaram que PREVER VITÓRIAS é inútil (sempre ~50%).
Este módulo foca no que realmente importa: QUANDO PARAR.

Simula várias estratégias de stop-loss / stop-win e compara:
  - Estratégia A: Apostar até acabar a banca  (sem controle)
  - Estratégia B: Stop-loss em -X% do saldo inicial
  - Estratégia C: Stop-win em +X% do saldo inicial
  - Estratégia D: Stop após N perdas consecutivas
  - Estratégia E: Combinada (stop-loss + stop-win)

Métricas por estratégia:
  - Taxa de sessões lucrativas
  - Lucro médio por sessão
  - Drawdown máximo
  - Tempo médio até parar (em jogadas)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CORES = {"bg": "#f8fafc", "lucro": "#10b981", "perda": "#ef4444",
         "primary": "#3b82f6", "text": "#1e293b"}


# ─────────────────────────────────────────────────────────
# ESTRATÉGIAS
# ─────────────────────────────────────────────────────────

def estrategia_apostar_tudo(df: pd.DataFrame, **kwargs) -> dict:
    """Aposta até a banca explodir (sem controle)."""
    return _simular(df, stop_loss_pct=None, stop_win_pct=None, max_derrota_seq=None,
                    nome="Sem controle")


def estrategia_stop_loss(df: pd.DataFrame, stop_loss_pct: float = 0.30, **kwargs) -> dict:
    """Para quando perde X% do saldo inicial."""
    return _simular(df, stop_loss_pct=stop_loss_pct, stop_win_pct=None, max_derrota_seq=None,
                    nome=f"Stop-Loss {-stop_loss_pct:.0%}")


def estrategia_stop_win(df: pd.DataFrame, stop_win_pct: float = 0.30, **kwargs) -> dict:
    """Para quando ganha X% do saldo inicial."""
    return _simular(df, stop_loss_pct=None, stop_win_pct=stop_win_pct, max_derrota_seq=None,
                    nome=f"Stop-Win +{stop_win_pct:.0%}")


def estrategia_stop_ambos(df: pd.DataFrame, stop_loss_pct: float = 0.20,
                          stop_win_pct: float = 0.20, **kwargs) -> dict:
    """Stop-loss + stop-win."""
    return _simular(df, stop_loss_pct=stop_loss_pct, stop_win_pct=stop_win_pct,
                    max_derrota_seq=None, nome=f"SL {-stop_loss_pct:.0%} / SW +{stop_win_pct:.0%}")


def estrategia_anti_tilt(df: pd.DataFrame, max_derrota_seq: int = 5, **kwargs) -> dict:
    """Para após N perdas consecutivas (evita tilt)."""
    return _simular(df, stop_loss_pct=None, stop_win_pct=None,
                    max_derrota_seq=max_derrota_seq,
                    nome=f"Máx {max_derrota_seq} perdas seguidas")


# ─────────────────────────────────────────────────────────
# NÚCLEO DA SIMULAÇÃO
# ─────────────────────────────────────────────────────────

def _simular(df: pd.DataFrame, stop_loss_pct: float | None,
             stop_win_pct: float | None, max_derrota_seq: int | None,
             nome: str) -> dict:
    """Simula UMA sessão completa seguindo a estratégia."""
    saldo_inicial = float(df["aposta"].iloc[0]) * 100   # banca = 100 apostas
    saldo = saldo_inicial
    jogadas_feitas = 0
    perdas_consecutivas = 0
    lucro_max = 0
    drawdown_max = 0
    pico = saldo_inicial

    for _, row in df.iterrows():
        aposta = float(row["aposta"])
        ganho = float(row["ganho"])
        lucro = ganho - aposta

        if saldo < aposta:
            break  # banca insuficiente

        saldo += lucro
        jogadas_feitas += 1
        pico = max(pico, saldo)
        drawdown_max = max(drawdown_max, pico - saldo)

        # Atualiza contador de perdas
        if lucro < 0:
            perdas_consecutivas += 1
        else:
            perdas_consecutivas = 0

        # Regras de parada
        variacao = (saldo - saldo_inicial) / saldo_inicial

        if stop_loss_pct is not None and variacao <= -stop_loss_pct:
            break
        if stop_win_pct is not None and variacao >= stop_win_pct:
            break
        if max_derrota_seq is not None and perdas_consecutivas >= max_derrota_seq:
            break

    lucro_final = saldo - saldo_inicial
    roi = lucro_final / saldo_inicial

    return {
        "estrategia": nome,
        "jogadas": jogadas_feitas,
        "saldo_final": saldo,
        "lucro": lucro_final,
        "roi": roi,
        "drawdown_max": drawdown_max,
        "lucrou": lucro_final > 0,
    }


# ─────────────────────────────────────────────────────────
# COMPARAÇÃO DE ESTRATÉGIAS
# ─────────────────────────────────────────────────────────

def comparar_estrategias(df: pd.DataFrame, num_sessoes: int = 200,
                         pasta_saida: str | Path = "images") -> pd.DataFrame:
    """
    Compara estratégias em N sessões independentes.
    Cada sessão = uma amostra aleatória de jogadas do histórico.
    """
    estrategias = [
        estrategia_apostar_tudo,
        lambda d: estrategia_stop_loss(d, stop_loss_pct=0.30),
        lambda d: estrategia_stop_loss(d, stop_loss_pct=0.20),
        lambda d: estrategia_stop_win(d, stop_win_pct=0.30),
        lambda d: estrategia_stop_ambos(d, stop_loss_pct=0.20, stop_win_pct=0.20),
        lambda d: estrategia_anti_tilt(d, max_derrota_seq=5),
        lambda d: estrategia_anti_tilt(d, max_derrota_seq=3),
    ]

    resultados = []
    tamanho_amostra = min(300, len(df))

    print(f"\n🎰 Simulando {num_sessoes} sessões por estratégia "
          f"(amostra de {tamanho_amostra} jogadas cada)")

    for est in estrategias:
        sessoes = []
        rng = np.random.default_rng(42)
        for _ in range(num_sessoes):
            idx_inicio = rng.integers(0, len(df) - tamanho_amostra)
            amostra = df.iloc[idx_inicio:idx_inicio + tamanho_amostra].reset_index(drop=True)
            sessoes.append(est(amostra))
        sessoes_df = pd.DataFrame(sessoes)

        resumo = {
            "estrategia": sessoes_df["estrategia"].iloc[0],
            "sessoes_lucrativas_%": sessoes_df["lucrou"].mean() * 100,
            "lucro_medio": sessoes_df["lucro"].mean(),
            "lucro_mediano": sessoes_df["lucro"].median(),
            "roi_medio_%": sessoes_df["roi"].mean() * 100,
            "drawdown_max_medio": sessoes_df["drawdown_max"].mean(),
            "jogadas_media": sessoes_df["jogadas"].mean(),
        }
        resultados.append(resumo)
        print(f"  ✓ {resumo['estrategia']:30s} → "
              f"{resumo['sessoes_lucrativas_%']:.0f}% lucrativas, "
              f"ROI médio {resumo['roi_medio_%']:+.1f}%")

    tabela = pd.DataFrame(resultados).sort_values("roi_medio_%", ascending=False)
    tabela.to_csv("data/resultados_banca.csv", index=False)

    _grafico_comparar_estrategias(tabela, Path(pasta_saida) / "banca_01_comparacao.png")
    _grafico_drawdown_por_estrategia(df, estrategias, num_sessoes,
                                     Path(pasta_saida) / "banca_02_drawdowns.png")

    print("\n📊 RANKING DE ESTRATÉGIAS (ordenado por ROI médio)")
    print("=" * 90)
    print(tabela.to_string(index=False,
                           float_format=lambda x: f"{x:.2f}"
                           if "roi" in str(x) or "lucro" in str(x) or "drawdown" in str(x)
                           else f"{x:.0f}"))

    return tabela


def _grafico_comparar_estrategias(tabela: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor=CORES["bg"])
    cores = [CORES["lucro"] if r >= 0 else CORES["perda"]
             for r in tabela["roi_medio_%"]]
    bars = ax.barh(tabela["estrategia"], tabela["roi_medio_%"], color=cores, edgecolor="white")
    for b, v in zip(bars, tabela["roi_medio_%"]):
        ax.text(v + (1 if v >= 0 else -1), b.get_y() + b.get_height() / 2,
                f"{v:+.1f}%", va="center",
                ha="left" if v >= 0 else "right", fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("ROI médio por sessão (%)")
    ax.set_title("Comparação de estratégias de gestão de banca",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_drawdown_por_estrategia(df, estrategias, num_sessoes, path):
    """Mostra a distribuição de drawdowns por estratégia (boxplot)."""
    data_draw = []
    labels = []
    rng = np.random.default_rng(42)
    tamanho = min(300, len(df))

    for est in estrategias:
        draws = []
        for _ in range(num_sessoes):
            idx_inicio = rng.integers(0, len(df) - tamanho)
            amostra = df.iloc[idx_inicio:idx_inicio + tamanho].reset_index(drop=True)
            r = est(amostra)
            draws.append(r["drawdown_max"])
        data_draw.append(draws)
        labels.append(est(amostra)["estrategia"])

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=CORES["bg"])
    bp = ax.boxplot(data_draw, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(CORES["primary"])
        patch.set_alpha(0.5)
    ax.set_ylabel("Drawdown máximo (R$)")
    ax.set_title("Drawdown máximo por estratégia (quanto menor, melhor)",
                 fontsize=13, fontweight="bold", color=CORES["text"], pad=12)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


# ─────────────────────────────────────────────────────────
# MÓDULO DE RECOMENDAÇÃO
# ─────────────────────────────────────────────────────────

def recomendar_estrategia(tabela_resultados: pd.DataFrame) -> str:
    """Recomenda a melhor estratégia baseada no melhor equilíbrio ROI vs drawdown."""
    df = tabela_resultados.copy()
    # Score = ROI normalizado - 0.5 * drawdown normalizado
    roi_norm = (df["roi_medio_%"] - df["roi_medio_%"].min()) / \
               (df["roi_medio_%"].max() - df["roi_medio_%"].min() + 1e-9)
    dd_norm = (df["drawdown_max_medio"] - df["drawdown_max_medio"].min()) / \
              (df["drawdown_max_medio"].max() - df["drawdown_max_medio"].min() + 1e-9)
    df["score"] = roi_norm - 0.5 * dd_norm
    melhor = df.sort_values("score", ascending=False).iloc[0]

    rec = (
        f"\n🎯 RECOMENDAÇÃO:\n"
        f"   A estratégia '{melhor['estrategia']}' oferece o melhor equilíbrio\n"
        f"   entre retorno ({melhor['roi_medio_%']:+.1f}% ROI) e risco\n"
        f"   (drawdown médio R$ {melhor['drawdown_max_medio']:.0f}).\n"
    )
    print(rec)
    return melhor["estrategia"]


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    tabela = comparar_estrategias(df)
    recomendar_estrategia(tabela)
