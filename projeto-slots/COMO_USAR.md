# 🎓 Guia Didático — Como usar o Projeto Slots

> Passo a passo detalhado, do zero até rodar tudo.

---

## 📋 Pré-requisitos

Você precisa ter instalado:

| Ferramenta | Versão mínima | Como verificar |
|------------|---------------|----------------|
| Python | 3.10+ | `python --version` |
| pip | qualquer | `pip --version` |

Se não tem Python, baixe em [python.org](https://www.python.org/downloads/).
**No Windows, marque "Add Python to PATH"** durante a instalação.

---

## 🗂️ Passo 1 — Estrutura de pastas

Coloque estes arquivos na sua pasta `projeto-slots/`:

```
projeto-slots/
├── main.py              ← orquestrador (o "botão play")
├── gerador.py           ← simulador de dados
├── eda.py               ← análise exploratória
├── modelo.py            ← treinamento de modelos
├── banca.py             ← gestão de banca
├── README.md            ← visão geral do projeto
├── COMO_USAR.md         ← este arquivo
├── requirements.txt     ← lista de bibliotecas
├── data/                ← CSV gerados vão aqui (criar vazia)
├── models/              ← modelos salvos vão aqui (criar vazia)
├── images/              ← gráficos vão aqui (criar vazia)
└── reports/             ← relatórios vão aqui (criar vazia)
```

> 💡 **O que cada pasta faz:**
> - `data/` → onde ficam os CSVs (input e output)
> - `models/` → modelos treinados salvos em `.joblib` (formato binário do sklearn)
> - `images/` → PNGs dos gráficos
> - `reports/` → relatórios HTML/MD futuros

---

## 🐍 Passo 2 — Criar ambiente virtual

> **Por que?** Evita conflitos entre projetos Python. Cada projeto tem suas próprias libs isoladas.

### No Windows (PowerShell ou CMD):

```powershell
cd projeto-slots
python -m venv venv
venv\Scripts\activate
```

### No Mac/Linux:

```bash
cd projeto-slots
python3 -m venv venv
source venv/bin/activate
```

> ✅ **Como saber se funcionou:** o terminal deve mostrar `(venv)` antes do caminho:
> ```
> (venv) C:\Users\voce\projeto-slots>
> ```

---

## 📦 Passo 3 — Instalar dependências

```bash
pip install -r requirements.txt
```

> **O que esse arquivo contém:**
> ```
> pandas>=2.0.0        ← manipulação de tabelas
> numpy>=1.24.0        ← cálculos numéricos
> scikit-learn>=1.3.0  ← modelos de ML
> matplotlib>=3.7.0    ← gráficos
> seaborn>=0.12.0      ← gráficos estatísticos
> joblib>=1.3.0        ← salvar/carregar modelos
> xgboost>=2.0.0       ← modelo extra (opcional)
> ```

⏱️ Demora ~30 segundos.

> ✅ **Como saber se funcionou:** nenhuma mensagem de erro vermelha. Se aparecer "Successfully installed..." no final, tá ok.

---

## 🧪 Passo 4 — Teste rápido (sanity check)

Antes de rodar o pipeline completo, confirme que tudo está conectado:

```bash
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, joblib; print('✅ Tudo OK!')"
```

Deve imprimir: `✅ Tudo OK!`

---

## 🚀 Passo 5 — Rodar o pipeline completo

```bash
python main.py
```

### O que vai acontecer (em ordem):

```
======================================================================
  🎰  ETAPA 1/4 — GERAÇÃO DE DADOS SINTÉTICOS (RTP 96%)
======================================================================
✅ Dataset gerado: 5,000 jogadas
📊 RTP real simulado: 100.20%  (alvo: 96%)
💾 Salvo em data/slots_historico.csv
   ⏱️ ~2 segundos

======================================================================
  📊  ETAPA 2/4 — ANÁLISE EXPLORATÓRIA (EDA)
======================================================================
[6 gráficos PNG salvos em images/]
   ⏱️ ~3 segundos

======================================================================
  🧠  ETAPA 3/4 — TREINAMENTO E COMPARAÇÃO DE MODELOS
======================================================================
[4 modelos treinados e comparados]
[Melhor modelo salvo em models/melhor_modelo.joblib]
   ⏱️ ~3 segundos

======================================================================
  💰  ETAPA 4/4 — GESTÃO DE BANCA (simulação)
======================================================================
[7 estratégias testadas em 200 sessões cada]
   ⏱️ ~4 segundos

======================================================================
  ✅  CONCLUSÃO
======================================================================
Tempo total: ~12 segundos
```

---

## 📖 Passo 6 — Como ler os resultados

### Em `data/slots_historico.csv`:

| Coluna | Significado |
|--------|-------------|
| `id_jogada` | número sequencial (0, 1, 2, ...) |
| `aposta` | valor apostado (1, 2, 5 ou 10) |
| `ganho` | quanto ganhou nessa rodada (0 se perdeu) |
| `lucro` | `ganho - aposta` (negativo se perdeu) |
| `saldo_acumulado` | soma de todos os lucros até aqui |
| `venceu` | 1 se ganhou, 0 se perdeu |
| `hora` | timestamp (1 min entre jogadas) |

### Em `images/`:

| Prefixo | O que mostra |
|---------|--------------|
| `eda_01..06` | análise exploratória (distribuições, saldos, heatmap) |
| `modelo_01..02` | comparação de modelos e matriz de confusão |
| `banca_01..02` | estratégias de gestão e drawdowns |

### Em `models/`:

| Arquivo | O que é |
|---------|---------|
| `melhor_modelo.joblib` | modelo treinado (Random Forest ou Gradient Boosting) |
| `scaler.joblib` | normalizador usado internamente |

---

## 🔬 Passo 7 — Rodar partes individuais

Quer testar só uma etapa? Cada script funciona sozinho:

```bash
# Só gerar dados
python gerador.py

# Só análise exploratória (lê o CSV existente)
python eda.py

# Só treinar modelos
python modelo.py

# Só simular estratégias
python banca.py
```

> **Quando usar?** Quando você modificar uma função específica e quiser ver o efeito sem rodar tudo.

---

## 🛠️ Passo 8 — Customizações comuns

### Mudar quantidade de jogadas

Edite `main.py`:
```python
df = gerar_dados_slots(num_jogadas=5000, seed=42)
#                        ↑ mude pra 10000, 50000, etc.
```

### Mudar RTP alvo

Edite `gerador.py`:
```python
RTP_ALVO = 0.96    # mude pra 0.92 (slot difícil) ou 0.99 (slot fácil)
```

### Adicionar nova estratégia de banca

Em `banca.py`, adicione:
```python
def estrategia_nova(df, **kwargs) -> dict:
    """Para quando saldo dobrar ou cair pela metade."""
    return _simular(df, stop_loss_pct=0.50, stop_win_pct=1.00,
                    max_derrota_seq=None, nome="Dobra ou metade")
```
Depois adicione na lista `estrategias` em `comparar_estrategias()`.

### Adicionar nova feature

Em `modelo.py`, na função `engenharia_features()`:
```python
df["minha_feature"] = df["aposta"] * df["venceu"]  # exemplo
```
E adicione `"minha_feature"` à lista `FEATURES`.

---

## 🚨 Troubleshooting

| Erro | Causa | Solução |
|------|-------|---------|
| `ModuleNotFoundError: No module named 'sklearn'` | Não instalou dependências | Rode `pip install -r requirements.txt` |
| `FileNotFoundError: data/slots_historico.csv` | CSV não foi gerado | Rode `python gerador.py` primeiro |
| `python: command not found` | Python não está no PATH | Reinstale marcando "Add to PATH" |
| `(venv)` não aparece no terminal | Ambiente não foi ativado | Rode o comando de activate novamente |
| `Permission denied` ao criar venv | Pasta sem permissão | Rode como admin ou mude de pasta |

---

## 🎯 Próximos passos sugeridos

Depois de rodar tudo, experimente:

1. **Aumentar dados**: mude `NUM_JOGADAS = 50000` em `gerador.py`. Os modelos vão convergir melhor.
2. **Testar outros modelos**: adicione SVM, KNN, ou uma rede neural simples em `modelo.py`.
3. **Simular seu próprio estilo**: crie uma função de estratégia em `banca.py` que reflita seu comportamento real.
4. **Analisar com dados reais**: se tiver um CSV de outro jogo, basta colocar em `data/` e adaptar o `gerador.py` (que vira só leitor).

---

## ❓ Dúvidas frequentes

**P: O modelo "melhor" é confiável?**
R: Não! Como você verá no output, todos têm F1 ≈ 0. Salvo só pra demonstrar o pipeline.

**P: Por que a acurácia é 84% se "não funciona"?**
R: Porque 85% das jogadas são perdas. Chutar "perdeu" sempre já dá 85%. É a "armadilha da acurácia" em dados desbalanceados.

**P: Posso usar em produção?**
R: Não. Slots têm RTP < 100% e RNG certificado. Nenhum modelo ganha dinheiro a longo prazo. Este projeto é educacional.

**P: Por que salvar o modelo se ele não funciona?**
R: Boa prática de MLOps. Em projetos reais você salvaria pra deploy. Aqui serve pra demonstrar o fluxo completo.

---

🎮 **Divirta-se explorando!** Os scripts são comentados em português e modulares — cada um faz uma coisa só, fácil de modificar.
