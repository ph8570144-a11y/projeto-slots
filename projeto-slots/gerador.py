"""
gerador.py — Simulador realista de slots (RTP 96%).
====================================================
CORREÇÃO DO BUG DO TUTORIAL:
  - A versão original tinha:  chance_vitoria = RTP / 2.5  (~38%)
                              multiplicador_médio = 7.0
                              RTP resultante ≈ 268%  ← ERRADO

  - Nova fórmula (consistente):  RTP = chance_vitoria * multiplicador_medio
                                  →  chance_vitoria = 0.96 / 7.0 ≈ 13.7%

Mantém o dataset com 7 colunas (id_jogada, aposta, ganho, lucro,
saldo_acumulado, venceu, hora) — compatível com o resto do projeto.
"""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# --- CONFIGURAÇÕES PADRÃO ---
RTP_ALVO = 0.96               # retorno teórico de 96%
MULTIPLICADORES = [2, 5, 10, 50, 100]
PROBS_MULTIPLICADOR = [0.60, 0.25, 0.10, 0.04, 0.01]   # média = 5.4

# Ajustado para RTP=0.96 e multiplicador médio ≈ 5.4
CHANCE_VITORIA = RTP_ALVO / np.average(MULTIPLICADORES, weights=PROBS_MULTIPLICADOR)
# ⇒ ≈ 0.1778 → 17.8% de vitórias (realista para slot volátil)


def gerar_dados_slots(
    num_jogadas: int = 5000,
    saldo_inicial: float = 1000.0,
    seed: int | None = 42,
    com_horario: bool = True,
) -> pd.DataFrame:
    """
    Gera um histórico sintético de jogadas em slot machine.

    Parâmetros
    ----------
    num_jogadas : int
        Quantidade de rodadas a simular.
    saldo_inicial : float
        Banca inicial do jogador.
    seed : int | None
        Semente para reprodutibilidade. None = aleatório.
    com_horario : bool
        Se True, gera timestamps espaçados (útil para EDA temporal).

    Retorna
    -------
    pd.DataFrame com colunas:
        id_jogada, aposta, ganho, lucro, saldo_acumulado, venceu, hora
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    multiplicador_medio = np.average(MULTIPLICADORES, weights=PROBS_MULTIPLICADOR)
    rtp_real_esperado = CHANCE_VITORIA * multiplicador_medio

    dados = []
    saldo_acumulado = -saldo_inicial  # começa "devendo" do cassino

    inicio = datetime.now() - timedelta(minutes=num_jogadas)

    for i in range(num_jogadas):
        aposta = random.choice([1.00, 2.00, 5.00, 10.00])
        venceu = random.random() < CHANCE_VITORIA

        ganho = 0.0
        if venceu:
            multiplicador = np.random.choice(MULTIPLICADORES, p=PROBS_MULTIPLICADOR)
            ganho = aposta * multiplicador

        lucro = ganho - aposta
        saldo_acumulado += lucro

        dados.append({
            "id_jogada": i,
            "aposta": aposta,
            "ganho": ganho,
            "lucro": lucro,
            "saldo_acumulado": saldo_acumulado,
            "venceu": int(venceu),
            "hora": inicio + timedelta(minutes=i) if com_horario else None,
        })

    df = pd.DataFrame(dados)

    rtp_real = df["ganho"].sum() / df["aposta"].sum()
    print(f"✅ Dataset gerado: {len(df):,} jogadas")
    print(f"📊 RTP real simulado: {rtp_real:.2%}  (alvo: {RTP_ALVO:.0%})")
    print(f"🎯 Chance de vitória: {CHANCE_VITORIA:.2%}  "
          f"(multiplicador médio: {multiplicador_medio:.2f})")
    print(f"💰 Lucro total: {df['lucro'].sum():+.2f}  "
          f"(saldo final: {df['saldo_acumulado'].iloc[-1]:+.2f})")

    return df


if __name__ == "__main__":
    df = gerar_dados_slots(5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    print(f"\n💾 Salvo em data/slots_historico.csv")
    print(df.head())
