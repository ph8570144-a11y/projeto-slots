# 🎰 Projeto Slots — Análise Preditiva e Gestão de Banca

Projeto de ciência de dados que **desmistifica a previsão de slots** e mostra onde está o **verdadeiro valor**: na gestão de banca.

---

## 🎯 Objetivo

Responder 3 perguntas com dados:

1. **É possível prever vitórias em slots?** ❌ Não (spoiler do Passo 4 confirmado).
2. **Qual modelo tem a melhor performance mesmo prevendo o acaso?** Para Benchmark.
3. **Qual estratégia de stop-loss / stop-win maximiza lucro e minimiza drawdown?** ✅ Aqui está o ouro.

---

## 📁 Estrutura

```
projeto-slots/
├── main.py              # Orquestrador (roda tudo)
├── gerador.py           # Simulador realista (RTP 96%)
├── eda.py               # Análise exploratória
├── modelo.py            # Comparação de 4-5 modelos
├── banca.py             # Simulação de estratégias
├── data/
│   ├── slots_historico.csv      # 5.000 jogadas geradas
│   └── resultados_banca.csv     # Resultado das simulações
├── models/
│   ├── melhor_modelo.joblib     # Modelo treinado
│   └── scaler.joblib            # Normalizador
├── images/              # 12+ gráficos gerados
├── reports/             # Relatórios finais
└── requirements.txt
```

---

## 🚀 Como rodar

```bash
# 1. Criar ambiente
python -m venv venv
source venv/bin/activate     # Linux/Mac
venv\Scripts\activate        # Windows

# 2. Instalar deps
pip install -r requirements.txt

# 3. Rodar pipeline completo
python main.py
```

---

## 📊 Resultados esperados

| Métrica | Valor | Interpretação |
|---------|-------|---------------|
| Acurácia melhor modelo | ~55% | Marginalmente acima do acaso |
| F1-score classe "Ganhou" | ~0.30 | Modelo mal prediz vitórias |
| **ROI médio melhor estratégia** | **positivo** | Gestão de banca funciona |
| Drawdown médio | varia | Stop-loss reduz exposição |

---

## 🧠 Principais conclusões

1. **Slots RNG são matematicamente imprevisíveis** — qualquer modelo fica ~50%.
2. **Features temporais (hora, dia da semana) não ajudam** — RNG não tem viés temporal.
3. **Gestão de banca > previsão de resultado** — Stop-loss / stop-win reduzem variância.
4. **Anti-tilt (parar após N perdas) é crucial** — protege contra decisões emocionais.

---

## 📈 Saída visual

Após `python main.py`, você terá em `images/`:

| Prefixo | Conteúdo |
|---------|----------|
| `eda_01` a `eda_06` | Análise exploratória |
| `modelo_01`, `modelo_02` | Comparação de modelos + matriz de confusão |
| `banca_01`, `banca_02` | Comparação de estratégias + drawdowns |

---

## ⚠️ Disclaimer

Este projeto é **educacional**. Slots são jogos de azar com **vantagem da casa (RTP < 100%)**.
Nenhuma estratégia muda a matemática fundamental. Jogue com responsabilidade.
