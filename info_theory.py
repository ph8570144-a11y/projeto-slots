"""
info_theory.py — Análise de Teoria da Informação.
================================================
Vai além da estatística clássica. Mede:
  - Entropia de Shannon: quanta informação cada evento carrega
  - Entropia condicional: depende do passado?
  - Mutual Information: passado ↔ futuro
  - Análise espectral (FFT): há周期 (ciclos) ocultos?
  - Permutation entropy: complexidade da série

Tudo isso tenta responder: "EXISTE ALGUMA estrutura nos dados?"
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats


def entropia_shannon(serie: np.ndarray, bins: int = 10) -> float:
    """Entropia de Shannon: H = -Σ p(x) log p(x)."""
    hist, _ = np.histogram(serie, bins=bins)
    p = hist / hist.sum()
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def entropia_condicional(serie: np.ndarray, n: int = 1, bins: int = 10) -> float:
    """
    Entropia condicional H(X_t | X_{t-n}).
    Se ≈ H(X) → passado não ajuda a prever.
    Se ≈ 0 → passado determina completamente o futuro.
    Suporta n=1 (1D). Para n>1 usa aproximação via correlação.
    """
    if n == 0:
        return entropia_shannon(serie, bins)

    # Versão 1D (n=1): usa joint de X_t e X_{t-1}
    if n == 1:
        x_now = serie[n:]
        x_past = serie[:-n]
        hist_joint, _, _ = np.histogram2d(x_past, x_now, bins=bins)
        p_joint = hist_joint / hist_joint.sum()
        hist_past, _ = np.histogram(x_past, bins=bins)
        p_past = hist_past / hist_past.sum()

        h = 0.0
        for i in range(p_joint.shape[0]):
            for j in range(p_joint.shape[1]):
                if p_joint[i, j] > 0 and p_past[i] > 0:
                    h -= p_joint[i, j] * np.log2(p_joint[i, j] / p_past[i])
        return h

    # Para n>1: usa MI como proxy (H(X|Y) = H(X) - I(X;Y))
    # Onde Y é a concatenação das últimas n amostras (codificadas via lag médio)
    h_x = entropia_shannon(serie[n:], bins)
    mi = mutual_information(serie[:-n], serie[n:], bins)
    return max(0, h_x - mi)


def mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y)."""
    h_x = entropia_shannon(x, bins)
    h_y = entropia_shannon(y, bins)
    hist_xy, _, _ = np.histogram2d(x, y, bins=bins)
    p_xy = hist_xy / hist_xy.sum()
    p_xy = p_xy[p_xy > 0]
    h_xy = -np.sum(p_xy * np.log2(p_xy))
    return h_x + h_y - h_xy


def permutation_entropy(serie: np.ndarray, ordem: int = 3, delay: int = 1) -> float:
    """
    Entropia de permutação: mede complexidade da série.
    Próximo de 1 → caótico/aleatório.
    Próximo de 0 → muito previsível.
    """
    import math
    n = len(serie) - (ordem - 1) * delay
    if n <= 0:
        return 0

    padroes = []
    for i in range(n):
        sublista = [serie[i + j * delay] for j in range(ordem)]
        padrao = tuple(np.argsort(sublista))
        padroes.append(padrao)

    valores, contagens = np.unique(padroes, return_counts=True)
    probs = contagens / contagens.sum()
    h = -np.sum(probs * np.log2(probs))
    h_max = np.log2(math.factorial(ordem))
    return h / h_max if h_max > 0 else 0


def analise_espectral(serie: np.ndarray, fs: float = 1.0) -> dict:
    """FFT + densidade espectral de potência (PSD)."""
    # Remove média
    x = serie - serie.mean()

    # FFT
    N = len(x)
    freqs = np.fft.rfftfreq(N, d=1 / fs)
    fft = np.abs(np.fft.rfft(x))

    # PSD via Welch
    freqs_welch, psd = signal.welch(x, fs=fs, nperseg=min(256, N // 4))

    # Picos espectrais
    picos_idx, props = signal.find_peaks(psd, height=np.median(psd) * 2)
    picos_freq = freqs_welch[picos_idx]
    picos_poder = props["peak_heights"]

    return {
        "freqs_fft": freqs,
        "fft": fft,
        "freqs_psd": freqs_welch,
        "psd": psd,
        "picos_freq": picos_freq,
        "picos_poder": picos_poder,
    }


def analise_completa(df: pd.DataFrame, pasta_saida: str | Path = "images") -> dict:
    """Bateria completa de análise info-teórica."""
    lucros = df["lucro"].values
    vitorias = df["venceu"].values.astype(float)
    apostas = df["aposta"].values

    print("\n🔬 ANÁLISE DE TEORIA DA INFORMAÇÃO")
    print("=" * 70)

    # 1. Entropia de Shannon
    h_lucros = entropia_shannon(lucros, bins=20)
    h_vitorias = entropia_shannon(vitorias, bins=2)
    h_apostas = entropia_shannon(apostas, bins=10)
    h_max_vitorias = 1.0  # binário = máximo 1 bit
    print(f"\n  📊 ENTROPIA DE SHANNON")
    print(f"     Lucros:    {h_lucros:.3f} bits")
    print(f"     Vitórias:  {h_vitorias:.3f} bits (max = {h_max_vitorias} bit)")
    print(f"     Apostas:   {h_apostas:.3f} bits")

    # 2. Entropia condicional
    h_cond_1 = entropia_condicional(vitorias, n=1, bins=2)
    h_cond_3 = entropia_condicional(vitorias, n=3, bins=2)
    print(f"\n  🔗 ENTROPIA CONDICIONAL")
    print(f"     H(vitória | passada):          {h_cond_1:.3f} bits")
    print(f"     H(vitória | últimas 3):        {h_cond_3:.3f} bits")
    print(f"     (Se ≈ 0 → passado prevê futuro; se ≈ H → independente)")

    # 3. Mutual Information
    mi_1 = mutual_information(vitorias[:-1], vitorias[1:], bins=2)
    mi_3 = mutual_information(vitorias[:-3], vitorias[3:], bins=2)
    print(f"\n  🔀 MUTUAL INFORMATION")
    print(f"     I(v_t ; v_t+1):   {mi_1:.4f} bits")
    print(f"     I(v_t ; v_t+3):   {mi_3:.4f} bits")
    print(f"     (Se ≈ 0 → variáveis independentes)")

    # 4. Permutation entropy
    pe_3 = permutation_entropy(vitorias, ordem=3)
    pe_5 = permutation_entropy(vitorias, ordem=5)
    print(f"\n  🌀 PERMUTATION ENTROPY (complexidade)")
    print(f"     Ordem 3: {pe_3:.3f}  (1.0 = caótico/aleatório)")
    print(f"     Ordem 5: {pe_5:.3f}")

    # 5. Análise espectral
    spec = analise_espectral(vitorias)
    print(f"\n  🌊 ANÁLISE ESPECTRAL (FFT)")
    print(f"     Picos espectrais significativos: {len(spec['picos_freq'])}")
    if len(spec['picos_freq']) > 0:
        for f, p in zip(spec['picos_freq'][:3], spec['picos_poder'][:3]):
            print(f"        freq = {f:.3f}, poder = {p:.3f}")

    # VEREDITO
    print("\n" + "─" * 70)
    if h_cond_1 > 0.9 * h_vitorias and mi_1 < 0.01 and pe_3 > 0.95:
        veredito = "✅ TOTALMENTE ALEATÓRIO (passado irrelevante)"
    elif h_cond_1 > 0.7 * h_vitorias and mi_1 < 0.05:
        veredito = "✅ ALEATÓRIO (padrão muito fraco, se houver)"
    else:
        veredito = "⚠️ PODE HAVER ALGUMA ESTRUTURA"
    print(f"  🎯 VEREDITO: {veredito}")

    # Gráficos
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _grafico_espectral(spec, pasta / "info_01_espectral.png")
    _grafico_info_resumo({
        "H(X)": h_lucros, "H(vit)": h_vitorias,
        "H(vit|past)": h_cond_1, "H(vit|3past)": h_cond_3,
    }, pasta / "info_02_entropias.png")

    return {
        "h_lucros": h_lucros, "h_vitorias": h_vitorias,
        "h_cond_1": h_cond_1, "h_cond_3": h_cond_3,
        "mi_1": mi_1, "mi_3": mi_3,
        "permutation_entropy_3": pe_3,
        "permutation_entropy_5": pe_5,
        "n_picos_espectrais": len(spec["picos_freq"]),
        "veredito": veredito,
    }


def _grafico_espectral(spec, path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), facecolor="#f8fafc")

    # FFT
    ax = axes[0]
    freqs = spec["freqs_fft"]
    fft = spec["fft"]
    ax.plot(freqs[:len(freqs) // 2], fft[:len(fft) // 2],
            color="#3b82f6", linewidth=0.8, alpha=0.8)
    ax.set_xlabel("Frequência")
    ax.set_ylabel("Magnitude FFT")
    ax.set_title("Espectro de frequências (FFT) — picos = ciclos periódicos",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#f8fafc")

    # PSD
    ax = axes[1]
    ax.semilogy(spec["freqs_psd"], spec["psd"], color="#8b5cf6", linewidth=1.2)
    if len(spec["picos_freq"]) > 0:
        ax.scatter(spec["picos_freq"], spec["picos_poder"],
                   color="#ef4444", s=80, zorder=5, label="Picos espectrais")
        ax.legend()
    ax.set_xlabel("Frequência")
    ax.set_ylabel("Densidade espectral (log)")
    ax.set_title("PSD (Welch) — picos vermelhos indicam周期 ocultos",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(alpha=0.3, which="both")
    ax.set_facecolor("#f8fafc")

    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


def _grafico_info_resumo(entropias, path):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#f8fafc")
    nomes = list(entropias.keys())
    valores = list(entropias.values())
    cores = ["#3b82f6", "#10b981", "#f59e0b", "#ec4899"]
    bars = ax.bar(nomes, valores, color=cores, edgecolor="white")
    for b, v in zip(bars, valores):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02,
                f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylabel("Entropia (bits)")
    ax.set_title("Entropias da série — quanto MENOR a condicional, mais previsível",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#f8fafc")
    plt.tight_layout()
    fig.savefig(path, dpi=110, facecolor="#f8fafc")
    plt.close(fig)


if __name__ == "__main__":
    from gerador import gerar_dados_slots
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    analise_completa(df)
