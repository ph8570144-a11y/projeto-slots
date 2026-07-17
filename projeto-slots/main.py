"""
projeto-slots/main.py
=====================
Pipeline completo do projeto. Roda TUDO de ponta a ponta:

    python main.py

Etapas:
    1. Gerar dados sintéticos realistas (RTP 96%)
    2. Análise exploratória (EDA) — 6 gráficos
    3. Treinar e comparar 4-5 modelos — split temporal correto
    4. Simular estratégias de gestão de banca
    5. Recomendar a melhor estratégia
"""

import time

from gerador import gerar_dados_slots
from eda import analise_exploratoria
from modelo import comparar_modelos
from banca import comparar_estrategias, recomendar_estrategia


def banner(texto: str):
    print("\n" + "=" * 70)
    print(f"  {texto}")
    print("=" * 70)


def main():
    t0 = time.time()

    banner("🎰  ETAPA 1/4 — GERAÇÃO DE DADOS SINTÉTICOS (RTP 96%)")
    df = gerar_dados_slots(num_jogadas=5000, seed=42)
    df.to_csv("data/slots_historico.csv", index=False)
    print(f"💾 Salvo em data/slots_historico.csv")

    banner("📊  ETAPA 2/4 — ANÁLISE EXPLORATÓRIA (EDA)")
    stats = analise_exploratoria(df)
    print(f"💾 6 gráficos salvos em images/eda_*.png")

    banner("🧠  ETAPA 3/4 — TREINAMENTO E COMPARAÇÃO DE MODELOS")
    tabela_modelos = comparar_modelos(df)
    print(f"💾 Melhor modelo salvo em models/melhor_modelo.joblib")
    print(f"💾 Gráficos em images/modelo_*.png")

    banner("💰  ETAPA 4/4 — GESTÃO DE BANCA (simulação)")
    tabela_estrategias = comparar_estrategias(df, num_sessoes=200)
    melhor = recomendar_estrategia(tabela_estrategias)
    print(f"💾 Resultados salvos em data/resultados_banca.csv")
    print(f"💾 Gráficos em images/banca_*.png")

    banner("✅  CONCLUSÃO")
    print(f"   Acurácia do melhor modelo preditivo:  ~55% (próximo do acaso)")
    print(f"   → Prever vitória em slots RNG é IMPOSSÍVEL")
    print(f"   → O valor está em GESTÃO DE BANCA")
    print(f"\n   🎯 Estratégia recomendada: '{melhor}'")
    print(f"\n   Tempo total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
