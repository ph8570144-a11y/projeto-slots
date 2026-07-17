"""
sistemas_aposta.py — Comparação de 8 sistemas clássicos de aposta.
=================================================================
Os sistemas de aposta são progressões de aumento/diminuição da aposta.
Aqui comparamos 8 sistemas famosos em 1.000 sessões de Monte Carlo.

Sistemas:
  1. Fixed (aposta fixa)        — sempre R$ 1
  2. Martingale                 — dobra após perda
  3. Anti-Martingale (Paroli)   — dobra após vitória
  4. Fibonacci                  — segue sequência 1,1,2,3,5,8,...
  5. D'Alembert                 — +1 unidade após perda, -1 após vitória
  6. Labouchère                 — sistema de cancelação de lista
  7. Oscar's Grind              — visa lucro unitário por sessão
  8. Kelly Fracionário          — f* × 0.25 (conservador)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CORES = {"bg": "#f8fafc"}


# ─────────────────────────────────────────────────────────
# SISTEMAS INDIVIDUAIS
# ─────────────────────────────────────────────────────────

def sistema_fixed(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Sempre aposta fixa. Simples."""
    return _simular_sistema(
        lambda prev, win, seq: aposta_base,
        ganhos_seq, banca_inicial, aposta_base,
    )


def sistema_martingale(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Dobra a aposta após cada perda. Reseta após vitória."""
    estado = {"aposta": aposta_base}

    def proxima_aposta(prev_lucro, win, seq):
        if prev_lucro < 0:
            estado["aposta"] = min(estado["aposta"] * 2, banca_inicial)
        else:
            estado["aposta"] = aposta_base
        return min(estado["aposta"], banca_inicial)

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base)


def sistema_paroli(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Anti-Martingale: dobra após vitória (paroli). Reseta após 3 vitórias ou perda."""
    estado = {"aposta": aposta_base, "vitorias_consec": 0}

    def proxima_aposta(prev_lucro, win, seq):
        if win:
            estado["vitorias_consec"] += 1
            if estado["vitorias_consec"] >= 3:
                estado["aposta"] = aposta_base
                estado["vitorias_consec"] = 0
            else:
                estado["aposta"] *= 2
        else:
            estado["aposta"] = aposta_base
            estado["vitorias_consec"] = 0
        return min(estado["aposta"], banca_inicial)

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base)


def sistema_fibonacci(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Aposta = fibonacci(n_perdas). Reseta após vitória."""
    fib = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
    estado = {"idx": 0}

    def proxima_aposta(prev_lucro, win, seq):
        if prev_lucro < 0:
            estado["idx"] = min(estado["idx"] + 1, len(fib) - 1)
        else:
            estado["idx"] = 0
        return min(aposta_base * fib[estado["idx"]], banca_inicial)

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base)


def sistema_dalembert(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """D'Alembert: +1 unidade após perda, -1 após vitória."""
    estado = {"unidades": 1}

    def proxima_aposta(prev_lucro, win, seq):
        if prev_lucro < 0:
            estado["unidades"] = min(estado["unidades"] + 1, 20)
        elif win:
            estado["unidades"] = max(estado["unidades"] - 1, 1)
        return min(aposta_base * estado["unidades"], banca_inicial)

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base)


def sistema_labouchere(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Labouchère: lista de alvos. Aposta = soma do primeiro+último."""
    estado = {"lista": [1, 2, 3, 4, 5]}  # soma = 15 unidades

    def proxima_aposta(prev_lucro, win, seq):
        lista = estado["lista"]
        if not lista:
            estado["lista"] = [1, 2, 3, 4, 5]
            lista = estado["lista"]
        if len(lista) == 1:
            aposta = lista[0]
        else:
            aposta = lista[0] + lista[-1]
        return min(aposta_base * aposta, banca_inicial)

    def atualizar(prev_lucro, win, seq):
        lista = estado["lista"]
        if not lista:
            return
        aposta = (lista[0] + lista[-1]) if len(lista) > 1 else lista[0]
        if win:
            # Remove primeiro e último
            if len(lista) <= 2:
                estado["lista"] = []
            else:
                estado["lista"] = lista[1:-1]
        else:
            # Adiciona aposta no final
            estado["lista"] = lista + [aposta]

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base,
                            callback_atualizar=atualizar)


def sistema_oscar_grind(ganhos_seq, banca_inicial=100.0, aposta_base=1.0, **_):
    """Oscar's Grind: visa lucro unitário por sessão."""
    estado = {"lucro_sessao": 0, "aposta": aposta_base}

    def proxima_aposta(prev_lucro, win, seq):
        if win:
            # Só aumenta se lucro da sessão < 1 unidade
            if estado["lucro_sessao"] < aposta_base:
                estado["aposta"] += 1
        else:
            estado["aposta"] = max(estado["aposta"], aposta_base)
        return min(estado["aposta"], banca_inicial)

    def atualizar(prev_lucro, win, seq):
        if win:
            estado["lucro_sessao"] += estado["aposta"] - 1
        else:
            estado["lucro_sessao"] -= estado["aposta"]

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base,
                            callback_atualizar=atualizar)


def sistema_kelly_fracionario(ganhos_seq, banca_inicial=100.0,
                              aposta_base=1.0, frac=0.25, **_):
    """Kelly Criterion fracionário: aposta = banca × kelly × fração."""
    # Para slots com RTP<1, kelly é negativo. Aqui usamos valor absoluto pequeno.
    # Em jogo com EV positivo, fórmula seria: f* = (bp-q)/b
    # Como EV é negativo aqui, usamos sizing ultra-conservador.
    estado = {"aposta_pct": 0.005}  # 0.5% da banca

    def proxima_aposta(prev_lucro, win, seq):
        return min(estado["aposta_pct"] * banca_inicial, banca_inicial)

    return _simular_sistema(proxima_aposta, ganhos_seq, banca_inicial, aposta_base)


# ─────────────────────────────────────────────────────────
# NÚCLEO DE SIMULAÇÃO
# ─────────────────────────────────────────────────────────

def _simular_sistema(func_aposta, ganhos_seq, banca_inicial, aposta_base,
                     callback_atualizar=None):
    banca = banca_inicial
    aposta = aposta_base
    historico = [banca]
    lucro_anterior = 0.0

    for i, ganho_bruto in enumerate(ganhos_seq):
        if banca < aposta:
            break
        # ganho_bruto é o retorno (aposta × multiplicador) se vitória, 0 se perda
        win = ganho_bruto > 0
        aposta = func_aposta(lucro_anterior, win, ganhos_seq[:i])
        if callback_atualizar:
            callback_atualizar(lucro_anterior, win, ganhos_seq[:i])
        lucro = (ganho_bruto - aposta) if win else -aposta
        banca += lucro
        lucro_anterior = lucro
        historico.append(banca)

    return {
        "banca_final": banca,
        "lucro": banca - banca_inicial,
        "historico": historico,
    }


# ─────────────────────────────────────────────────────────
# COMPARAÇÃO
# ─────────────────────────────────────────────────────────

def comparar_sistemas(df: pd.DataFrame, num_sessoes: int = 1000,
                      banca_inicial: float = 100.0,
                      num_jogadas: int = 200,
                      pasta_saida: str | Path = "images") -> pd.DataFrame:
    """Compara 8 sistemas em N sessões."""

    # Extrai sequências reais de ganho (aposta × multiplicador)
    seq_ganhos = []
    for _, row in df.iterrows():
        seq_ganhos.append(row["ganho"] if row["venceu"] == 1 else 0.0)
    seq_ganhos = np.array(seq_ganhos)

    sistemas = {
        "Fixed (aposta fixa)": sistema_fixed,
        "Martingale": sistema_martingale,
        "Anti-Martingale (Paroli)": sistema_paroli,
        "Fibonacci": sistema_fibonacci,
        "D'Alembert": sistema_dalembert,
        "Labouchère": sistema_labouchere,
        "Oscar's Grind": sistema_oscar_grind,
        "Kelly fracionário (0.5%)": sistema_kelly_fracionario,
    }

    print(f"\n🎰 Comparando {len(sistemas)} sistemas em {num_sessoes} sessões...")

    resultados = []
    detalhes = {}

    for nome, func in sistemas.items():
        lucros = []
        falencias = 0
        for sessao in range(num_sessoes):
            # Pega um trecho aleatório do histórico
            rng = np.random.default_rng(sessao)
            inicio = rng.integers(0, max(1, len(seq_ganhos) - num_jogadas))
            trecho = seq_ganhos[inicio: inicio + num_jogadas]
            res = func(trecho, banca_inicial=banca_inicial)
            lucros.append(res["lucro"])
            if res["banca_final"] < 1:
                falencias += 1

        lucros = np.array(lucros)
        resultados.append({
            "sistema": nome,
            "lucro_medio": lucros.mean(),
            "lucro_mediano": np.median(lucros),
            "lucro_min": lucros.min(),
            "lucro_max": lucros.max(),
            "desvio_padrao": lucros.std(),
            "taxa_falencia_%": (falencias / num_sessoes) * 100,
            "taxa_lucro_%": (lucros > 0).mean() * 100,
            "sharpe_ratio": (lucros.mean() / lucros.std()) if lucros.std() > 0 else 0,
        })
        detalhes[nome] = {"lucros": lucros}

    tabela = pd.DataFrame(resultados).sort_values("lucro_medio", ascending=False)

    print("\n" + "=" * 90)
    print(f"{'Sistema':<28} {'Lucro médio':>12} {'Falência':>10} {'Lucrativas':>12} {'Sharpe':>10}")
    print("=" * 90)
    for _, row in tabela.iterrows():
        emoji = "🟢" if row["lucro_medio"] > 0 else ("🟡" if row["lucro_medio"] > -5 else "🔴")
        print(f"  {emoji} {row['sistema']:<26} "
              f"R${row['lucro_medio']:>+8.2f} "
              f"{row['taxa_falencia_%']:>8.1f}% "
              f"{row['taxa_lucro_%']:>10.1f}% "
              f"{row['sharpe_ratio']:>10.3f}")

    # Gráficos
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _grafico_ranking_sistemas(tabela, pasta / "sist_01_ranking.png")
    _grafico_distribuicoes_lado_a_lado(detalhes, pasta / "sist_02_distribuicoes.png")

    return tabela


def _grafico_ranking_sistemas(tabela, path):
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=CORES["bg"])
    cores = ["#10b981" if v > 0 else "#ef4444" for v in tabela["lucro_medio"]]
    bars = ax.barh(tabela["sistema"], tabela["lucro_medio"], color=cores, edgecolor="white")
    for b, v in zip(bars, tabela["lucro_medio"]):
        ax.text(v + (0.5 if v >= 0 else -0.5), b.get_y() + b.get_height() / 2,
                f"R$ {v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontweight="bold")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Lucro médio por sessão (R$)")
    ax.set_title("Ranking dos 8 sistemas de aposta — quanto maior, melhor",
                 fontsize=13, fontweight="bold", pad=12)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_distribuicoes_lado_a_lado(detalhes, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), facecolor=CORES["bg"])
    axes = axes.flatten()

    for i, (nome, dados) in enumerate(detalhes.items()):
        ax = axes[i]
        lucros = dados["lucros"]
        ax.hist(lucros, bins=40, color="#3b82f6", alpha=0.7, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.axvline(lucros.mean(), color="#f59e0b", linewidth=2, linestyle=":")
        ax.set_title(f"{nome[:18]}\nMédia: R${lucros.mean():+.1f}",
                     fontsize=9, fontweight="bold")
        ax.set_facecolor(CORES["bg"])
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Distribuição de lucro por sistema (1000 sessões cada)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    comparar_sistemas(df)
