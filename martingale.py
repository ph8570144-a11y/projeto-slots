"""
martingale.py — Por que Martingale falha.
==========================================
A estratégia Martingale (dobrar a aposta após cada perda) é famosa.
Parece infalível: "em algum momento vai ganhar e recupero tudo".
MATEMATICAMENTE, ela quase sempre leva à falência.

Demonstra:
  1. A "ilusão" do Martingale: você ganha R$1, mas perde R$1000+
  2. Probabilidade real de falência vs payoff ilusório
  3. Distribuição final: bimodal (ou ganha pouco, ou perde muito)
  4. Comparação com "aposta fixa" (que é melhor em valor esperado)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CORES = {"primary": "#3b82f6", "danger": "#ef4444",
         "success": "#10b981", "warning": "#f59e0b", "bg": "#f8fafc"}


def simular_martingale(ganhos_discretos: np.ndarray, banca_inicial: float = 100.0,
                       aposta_base: float = 1.0, max_jogadas: int = 100) -> dict:
    """
    Simula Martingale em UMA sessão.
    Retorna histórico de banca e motivo de parada.
    """
    banca = banca_inicial
    aposta_atual = aposta_base
    sequencia_perdas = 0
    historico = [banca]
    parada_motivo = "max_jogadas"

    for jogada in range(max_jogadas):
        if banca < aposta_atual:
            parada_motivo = "falencia"
            break

        # Usa um resultado aleatório da série histórica
        idx = np.random.randint(0, len(ganhos_discretos))
        ganho = ganhos_discretos[idx]
        # ganho > 0 significa vitória; vamos simplificar: vitoria = 1 se random()<0.149
        vitoria = np.random.random() < 0.149  # ~ RTP 96%

        if vitoria:
            banca += aposta_atual * 5.4   # ganho médio ~ 5.4x aposta
            aposta_atual = aposta_base     # reseta após vitória
            sequencia_perdas = 0
            parada_motivo = "atingiu_meta"
            # Não paramos aqui — deixamos rodar até max_jogadas ou falência
        else:
            banca -= aposta_atual
            aposta_atual *= 2              # dobra após perda
            sequencia_perdas += 1

        historico.append(banca)

    return {
        "historico": historico,
        "banca_final": banca,
        "lucro": banca - banca_inicial,
        "parada_motivo": parada_motivo,
        "jogadas": len(historico) - 1,
    }


def simular_aposta_fixa(ganhos_discretos: np.ndarray, banca_inicial: float = 100.0,
                        aposta: float = 1.0, num_jogadas: int = 100) -> dict:
    """Simulação de aposta fixa (não-Martingale)."""
    banca = banca_inicial
    historico = [banca]

    for _ in range(num_jogadas):
        if banca < aposta:
            break
        vitoria = np.random.random() < 0.149
        if vitoria:
            banca += aposta * 5.4
        else:
            banca -= aposta
        historico.append(banca)

    return {
        "historico": historico,
        "banca_final": banca,
        "lucro": banca - banca_inicial,
    }


def comparar_martingale_vs_fixa(num_sessoes: int = 1000,
                                banca_inicial: float = 100.0,
                                num_jogadas: int = 100,
                                pasta_saida: str | Path = "images") -> dict:
    """Compara Martingale vs aposta fixa em muitas sessões."""

    # Usa série fixa (sempre a mesma sequência de vitórias/derrotas)
    np.random.seed(42)
    ganhos_discretos = np.array([1 if np.random.random() < 0.149 else 0
                                 for _ in range(num_jogadas * num_sessoes)])

    print(f"\n🎰 Simulando Martingale vs Aposta Fixa ({num_sessoes} sessões cada)")
    print(f"   Banca inicial: R$ {banca_inicial:.0f} | Apostas: até {num_jogadas} jogadas")

    martingales = []
    fixas = []

    rng = np.random.default_rng(42)
    for i in range(num_sessoes):
        rng.shuffle(ganhos_discretos)
        ganhos = ganhos_discretos[:num_jogadas] * 5.4  # transforma em valor de ganho
        # ... (na prática, jogadas de Martingale têm durações diferentes)

        # Versão simplificada: ambos rodam o mesmo número de jogadas
        m = simular_martingale(ganhos, banca_inicial, max_jogadas=num_jogadas)
        f = simular_aposta_fixa(ganhos, banca_inicial, num_jogadas=num_jogadas)

        martingales.append(m)
        fixas.append(f)

    # Estatísticas
    mart_lucros = np.array([m["lucro"] for m in martingales])
    fix_lucros = np.array([f["lucro"] for f in fixas])

    resultados = {
        "martingale": {
            "lucro_medio": mart_lucros.mean(),
            "lucro_mediano": np.median(mart_lucros),
            "lucro_min": mart_lucros.min(),
            "lucro_max": mart_lucros.max(),
            "taxa_falencia": np.mean([m["parada_motivo"] == "falencia" for m in martingales]),
            "desvio_padrao": mart_lucros.std(),
        },
        "aposta_fixa": {
            "lucro_medio": fix_lucros.mean(),
            "lucro_mediano": np.median(fix_lucros),
            "lucro_min": fix_lucros.min(),
            "lucro_max": fix_lucros.max(),
            "taxa_falencia": np.mean([f["banca_final"] < 1 for f in fixas]),
            "desvio_padrao": fix_lucros.std(),
        }
    }

    print("\n" + "=" * 70)
    print(f"{'Métrica':<25} {'Martingale':>20} {'Aposta Fixa':>20}")
    print("=" * 70)
    metricas_labels = [
        ("Lucro médio",          "lucro_medio",        "+R$ {:.2f}"),
        ("Lucro mediano",        "lucro_mediano",      "R$ {:.2f}"),
        ("Lucro mínimo",         "lucro_min",          "R$ {:.2f}"),
        ("Lucro máximo",         "lucro_max",          "R$ {:.2f}"),
        ("Desvio padrão",        "desvio_padrao",      "R$ {:.2f}"),
        ("Taxa de falência",     "taxa_falencia",      "{:.1%}"),
    ]
    for label, chave, fmt in metricas_labels:
        m_val = resultados["martingale"][chave]
        f_val = resultados["aposta_fixa"][chave]
        print(f"  {label:<23} {fmt.format(m_val):>20} {fmt.format(f_val):>20}")

    # Gráficos
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _grafico_distribuicao_lucros(mart_lucros, fix_lucros,
                                  pasta / "martingale_01_distribuicao.png")
    _grafico_trajetoria_exemplo(martingales[:5], fixas[:5],
                                 pasta / "martingale_02_trajetorias.png")
    _grafico_risco_falencia(martingales, fixas, banca_inicial,
                            pasta / "martingale_03_risco.png")

    print("\n💾 3 gráficos salvos em images/martingale_*.png")
    return resultados


def _grafico_distribuicao_lucros(mart: np.ndarray, fixa: np.ndarray, path: Path):
    """Histograma sobreposto das duas estratégias."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=CORES["bg"])
    bins = np.linspace(min(mart.min(), fixa.min()),
                       max(mart.max(), fixa.max()), 40)
    ax.hist(fixa, bins=bins, alpha=0.6, color=CORES["primary"],
            label=f"Aposta fixa (média R${fixa.mean():.0f})", edgecolor="white")
    ax.hist(mart, bins=bins, alpha=0.6, color=CORES["danger"],
            label=f"Martingale (média R${mart.mean():.0f})", edgecolor="white")
    ax.axvline(0, color="black", linewidth=1, linestyle="--", label="Break-even")
    ax.axvline(mart.mean(), color=CORES["danger"], linestyle=":", alpha=0.7)
    ax.axvline(fixa.mean(), color=CORES["primary"], linestyle=":", alpha=0.7)

    ax.set_xlabel("Lucro final (R$)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição de lucro final: Martingale vs Aposta Fixa\n"
                 "(Martingale: ou ganha pouco ou perde MUITO)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_trajetoria_exemplo(marts: list, fixas: list, path: Path):
    """Mostra algumas trajetórias individuais."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), facecolor=CORES["bg"])
    fig.suptitle("Trajetórias individuais (5 amostras) — Martingale em cima, Aposta Fixa embaixo",
                 fontsize=13, fontweight="bold", y=0.99)

    for i in range(3):
        # Martingale
        ax = axes[0, i]
        ax.plot(marts[i]["historico"], color=CORES["danger"], linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.fill_between(range(len(marts[i]["historico"])),
                        marts[i]["historico"], 0,
                        where=(np.array(marts[i]["historico"]) >= 0),
                        color=CORES["success"], alpha=0.2)
        ax.fill_between(range(len(marts[i]["historico"])),
                        marts[i]["historico"], 0,
                        where=(np.array(marts[i]["historico"]) < 0),
                        color=CORES["danger"], alpha=0.2)
        ax.set_title(f"Martingale #{i+1}  (final: R${marts[i]['banca_final']:.0f})",
                     fontsize=10)
        ax.set_facecolor(CORES["bg"])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("Banca (R$)")

        # Aposta fixa
        ax = axes[1, i]
        ax.plot(fixas[i]["historico"], color=CORES["primary"], linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.fill_between(range(len(fixas[i]["historico"])),
                        fixas[i]["historico"], 0,
                        where=(np.array(fixas[i]["historico"]) >= 0),
                        color=CORES["success"], alpha=0.2)
        ax.fill_between(range(len(fixas[i]["historico"])),
                        fixas[i]["historico"], 0,
                        where=(np.array(fixas[i]["historico"]) < 0),
                        color=CORES["danger"], alpha=0.2)
        ax.set_title(f"Aposta Fixa #{i+1}  (final: R${fixas[i]['banca_final']:.0f})",
                     fontsize=10)
        ax.set_xlabel("Jogadas")
        ax.set_facecolor(CORES["bg"])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("Banca (R$)")

    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


def _grafico_risco_falencia(marts, fixas, banca_inicial, path):
    """Curva de sobrevivência: % de sessões que ainda estão vivas."""
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=CORES["bg"])
    max_len = max(len(m["historico"]) for m in marts)

    mart_vivas = np.zeros(max_len)
    fixa_vivas = np.zeros(max_len)
    for i in range(max_len):
        mart_vivas[i] = np.mean([
            1 if i < len(m["historico"]) and m["historico"][i] > 0 else 0
            for m in marts
        ])
        fixa_vivas[i] = np.mean([
            1 if i < len(f["historico"]) and f["historico"][i] > 0 else 0
            for f in fixas
        ])

    jogadas = np.arange(max_len)
    ax.plot(jogadas, mart_vivas * 100, color=CORES["danger"],
            linewidth=2.5, label="Martingale")
    ax.plot(jogadas, fixa_vivas * 100, color=CORES["primary"],
            linewidth=2.5, label="Aposta Fixa")
    ax.fill_between(jogadas, 0, mart_vivas * 100, color=CORES["danger"], alpha=0.1)
    ax.fill_between(jogadas, 0, fixa_vivas * 100, color=CORES["primary"], alpha=0.1)

    ax.set_xlabel("Jogadas")
    ax.set_ylabel("% de sessões ainda com banca positiva")
    ax.set_title("Sobrevivência da banca ao longo do tempo\n"
                 "(Martingale vai a ZERO mais rápido!)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor=CORES["bg"])
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)

    res = comparar_martingale_vs_fixa(num_sessoes=1000, banca_inicial=100)

    print("\n" + "=" * 70)
    print("🎓 CONCLUSÃO: POR QUE MARTINGALE FALHA")
    print("=" * 70)
    print("""
  • A falência acontece com sequências longas de perdas (probável a longo prazo)
  • Quando você ganha, ganha POUCO (R$1 de lucro).
  • Quando perde, perde ENORME (toda a banca).
  • O valor médio é parecido com aposta fixa, mas o RISCO é muito maior.
  • Probabilidade de falência dobra a cada 2 perdas seguidas.
    """)
