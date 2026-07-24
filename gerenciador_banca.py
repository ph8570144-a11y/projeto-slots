import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import json
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURAÇÃO
# ============================================

st.set_page_config(
    page_title="Projeto Slots - Plataforma Completa",
    page_icon="🎰",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background: linear-gradient(180deg, #0a0a0f 0%, #0f172a 100%); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        padding: 20px; border-radius: 16px;
        border: 1px solid #334155;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    [data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 10px !important; text-transform: uppercase; letter-spacing: 2px; }
    [data-testid="stMetricValue"] { color: #f8fafc !important; font-size: 26px !important; font-weight: 800; }
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white; border: none; border-radius: 10px; padding: 12px 24px; font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] { background: #1e293b; border-radius: 10px; padding: 12px 24px; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); }
    .section-box {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        padding: 25px; border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 20px;
    }
    .section-title {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 15px;
    }
    .step-box {
        background: rgba(99, 102, 241, 0.1);
        border-left: 4px solid #6366f1;
        padding: 15px;
        margin: 10px 0;
        border-radius: 0 10px 10px 0;
    }
    .highlight { color: #fbbf24; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ============================================
# ARQUIVOS DE DADOS
# ============================================

ARQUIVO_BANCA = "data/bankroll_pro.json"

# ============================================
# ENGINE DE BANCA
# ============================================

class BankrollEngine:
    def __init__(self):
        self.dados = self.carregar()
    
    def carregar(self):
        padrao = {
            'banca_inicial': 1000.0, 'moeda': 'R$', 'apostas': [],
            'bancas_jogo': {}, 'metas': {'diaria': 50, 'semanal': 200, 'mensal': 800},
            'config': {'stop_loss': 20, 'stop_win': 50, 'aposta_max_pct': 5},
            'conquistas': []
        }
        if os.path.exists(ARQUIVO_BANCA):
            with open(ARQUIVO_BANCA, 'r') as f:
                dados = json.load(f)
            for chave, valor in padrao.items():
                if chave not in dados:
                    dados[chave] = valor
                elif isinstance(valor, dict):
                    for subchave, subvalor in valor.items():
                        if subchave not in dados[chave]:
                            dados[chave][subchave] = subvalor
            return dados
        return padrao
    
    def salvar(self):
        os.makedirs('data', exist_ok=True)
        with open(ARQUIVO_BANCA, 'w') as f:
            json.dump(self.dados, f, indent=2, default=str)
    
    def adicionar_aposta(self, valor, odd, resultado, jogo, obs=""):
        lucro = valor * (odd - 1) if resultado == 'ganhou' else -valor
        self.dados['apostas'].append({
            'data': datetime.now().isoformat(), 'valor': valor, 'odd': odd,
            'resultado': resultado, 'lucro': lucro, 'jogo': jogo, 'observacao': obs
        })
        if jogo not in self.dados['bancas_jogo']:
            self.dados['bancas_jogo'][jogo] = {'apostas': []}
        self.dados['bancas_jogo'][jogo]['apostas'].append({
            'data': datetime.now().isoformat(), 'valor': valor, 'odd': odd,
            'resultado': resultado, 'lucro': lucro
        })
        self.verificar_conquistas()
        self.salvar()
        return lucro
    
    def get_dataframe(self):
        if not self.dados['apostas']:
            return pd.DataFrame()
        df = pd.DataFrame(self.dados['apostas'])
        df['data'] = pd.to_datetime(df['data'])
        return df.sort_values('data')
    
    def metricas(self):
        df = self.get_dataframe()
        bi = self.dados['banca_inicial']
        if df.empty:
            return {k: 0 for k in ['banca_atual','lucro','roi','win_rate','apostas','odd_media','desvio','sharpe','max_dd','profit_factor','var95','seq_max','streak']}
        
        lucro = df['lucro'].sum()
        saldo = bi + df['lucro'].cumsum()
        peak = saldo.cummax()
        max_dd = (saldo - peak).min()
        df_dia = df.copy()
        df_dia['dia'] = df_dia['data'].dt.date
        diario = df_dia.groupby('dia')['lucro'].sum()
        sharpe = (diario.mean() / diario.std() * np.sqrt(252)) if diario.std() > 0 else 0
        gains = df[df['lucro'] > 0]['lucro'].sum()
        losses = abs(df[df['lucro'] < 0]['lucro'].sum())
        pf = gains / losses if losses > 0 else float('inf')
        seq = df['resultado'].eq('perdeu').astype(int)
        seq_max = seq.groupby((seq != seq.shift()).cumsum()).max()
        streak = 0
        ultimo = df.iloc[-1]['resultado']
        for i in range(len(df)-1, -1, -1):
            if df.iloc[i]['resultado'] == ultimo:
                streak += 1
            else:
                break
        
        return {
            'banca_atual': bi + lucro, 'lucro': lucro, 'roi': (lucro/bi)*100,
            'win_rate': (df['resultado'] == 'ganhou').mean()*100, 'apostas': len(df),
            'odd_media': df['odd'].mean(), 'desvio': df['lucro'].std(), 'sharpe': sharpe,
            'max_dd': max_dd, 'profit_factor': pf, 'var95': np.percentile(df['lucro'], 5),
            'seq_max': seq_max, 'streak': streak
        }
    
    def verificar_conquistas(self):
        m = self.metricas()
        conquistas = []
        if m['apostas'] >= 100: conquistas.append('🎖️ Centurião')
        if m['win_rate'] >= 60 and m['apostas'] >= 20: conquistas.append('🎯 Sharpshooter')
        if m['lucro'] > 0 and m['roi'] > 50: conquistas.append('💰 Lucro Alto')
        if m['streak'] >= 5 and m['lucro'] > 0: conquistas.append('🔥 Em Chamas')
        if m['sharpe'] > 1.5: conquistas.append('⚡ Sharpe Master')
        self.dados['conquistas'] = conquistas

# ============================================
# MACHINE LEARNING
# ============================================

class MLEngine:
    def __init__(self, engine):
        self.engine = engine
        self.modelo = None
        self.scaler = StandardScaler()
    
    def preparar_features(self, df):
        if len(df) < 20: return None, None
        df = df.copy()
        df['hora'] = df['data'].dt.hour
        df['dia_semana'] = df['data'].dt.dayofweek
        df['odd_log'] = np.log(df['odd'])
        df['win_rate_10'] = df['resultado'].eq('ganhou').astype(int).rolling(10).mean()
        df['win_rate_50'] = df['resultado'].eq('ganhou').astype(int).rolling(50).mean()
        df['lucro_acum_10'] = df['lucro'].rolling(10).sum()
        df['odd_media_10'] = df['odd'].rolling(10).mean()
        features = ['hora', 'dia_semana', 'odd_log', 'win_rate_10', 'win_rate_50', 'lucro_acum_10', 'odd_media_10']
        df = df.dropna(subset=features)
        if len(df) < 10: return None, None
        return df[features].values, (df['resultado'] == 'ganhou').astype(int).values
    
    def treinar(self):
        df = self.engine.get_dataframe()
        X, y = self.preparar_features(df)
        if X is None: return None
        X_scaled = self.scaler.fit_transform(X)
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        rf.fit(X_scaled, y)
        self.modelo = rf
        return {'accuracy': rf.score(X_scaled, y) * 100,
                'features': dict(zip(['hora','dia_semana','odd_log','win_rate_10','win_rate_50','lucro_acum_10','odd_media_10'], rf.feature_importances_))}
    
    def prever(self, odd):
        if self.modelo is None: return None
        agora = datetime.now()
        df = self.engine.get_dataframe()
        wr10 = (df['resultado'] == 'ganhou').astype(int).tail(10).mean() if len(df) >= 10 else 0.5
        wr50 = (df['resultado'] == 'ganhou').astype(int).tail(50).mean() if len(df) >= 50 else 0.5
        la10 = df['lucro'].tail(10).sum() if len(df) >= 10 else 0
        om10 = df['odd'].tail(10).mean() if len(df) >= 10 else 2.0
        features = np.array([[agora.hour, agora.weekday(), np.log(odd), wr10, wr50, la10, om10]])
        return self.modelo.predict_proba(self.scaler.transform(features))[0][1] * 100

# ============================================
# VALUE BETTING
# ============================================

class ValueBetEngine:
    def __init__(self, engine):
        self.engine = engine
    
    def analisar(self, odd):
        df = self.engine.get_dataframe()
        if df.empty or len(df) < 10: return None
        prob_implicita = (1 / odd) * 100
        odds_similares = df[(df['odd'] >= odd - 0.3) & (df['odd'] <= odd + 0.3)]
        prob_real = (odds_similares['resultado'] == 'ganhou').mean() * 100 if len(odds_similares) >= 5 else (df['resultado'] == 'ganhou').mean() * 100
        value = prob_real - prob_implicita
        kelly = max(0, (prob_real/100 * odd - 1) / (odd - 1) * 100) if odd > 1 else 0
        ev = (prob_real/100 * (odd - 1) - (1 - prob_real/100)) * 100
        return {'prob_implicita': prob_implicita, 'prob_real': prob_real, 'value': value,
                'kelly': kelly, 'ev': ev,
                'recomendacao': 'VALUE BET' if value > 5 else ('NEUTRO' if value > 0 else 'EVITAR')}

# ============================================
# MONTE CARLO
# ============================================

class MonteCarloEngine:
    def __init__(self, engine):
        self.engine = engine
    
    def simular(self, n_sim=1000, n_apostas=500, estrategia='flat'):
        df = self.engine.get_dataframe()
        if df.empty or len(df) < 10: return None
        wr = (df['resultado'] == 'ganhou').mean()
        odds = df['odd'].values
        bi = self.engine.dados['banca_inicial']
        resultados = []
        for _ in range(n_sim):
            banca = bi
            curva = [banca]
            stake_base = bi * 0.02
            for _ in range(n_apostas):
                if banca <= 0:
                    curva.append(0)
                    continue
                odd = np.random.choice(odds)
                if estrategia == 'flat': stake = min(stake_base, banca * 0.05)
                elif estrategia == 'kelly': stake = banca * max(0, (wr * odd - 1) / (odd - 1)) * 0.25
                else: stake = min(stake_base, banca * 0.05)
                banca += stake * (odd - 1) if np.random.random() < wr else -stake
                curva.append(max(0, banca))
            resultados.append(curva)
        return resultados
    
    def analise(self, resultados):
        if not resultados: return {}
        finais = np.array([r[-1] for r in resultados])
        bi = self.engine.dados['banca_inicial']
        return {
            'prob_lucro': np.mean(finais > bi) * 100, 'prob_bancarrota': np.mean(finais <= 0) * 100,
            'banca_media': np.mean(finais), 'melhor': np.max(finais), 'pior': np.min(finais),
            'p5': np.percentile(finais, 5), 'p95': np.percentile(finais, 95)
        }

# ============================================
# BACKTESTING
# ============================================

class BacktestEngine:
    def __init__(self, engine):
        self.engine = engine
    
    def testar(self, nome, params=None):
        df = self.engine.get_dataframe()
        if df.empty: return None
        bi = self.engine.dados['banca_inicial']
        banca = bi
        curva = [banca]
        
        if nome == 'flat':
            stake = bi * params.get('stake_pct', 2) / 100
            for _, row in df.iterrows():
                if banca <= 0: break
                valor = min(stake, banca)
                banca += valor * (row['odd'] - 1) if row['resultado'] == 'ganhou' else -valor
                curva.append(banca)
        elif nome == 'martingale':
            base = bi * params.get('stake_pct', 1) / 100
            stake = base
            for _, row in df.iterrows():
                if banca <= 0: break
                valor = min(stake, banca)
                if row['resultado'] == 'ganhou':
                    banca += valor * (row['odd'] - 1)
                    stake = base
                else:
                    banca -= valor
                    stake *= params.get('mult', 2)
                curva.append(banca)
        elif nome == 'kelly':
            wr = (df['resultado'] == 'ganhou').mean()
            odd_media = df['odd'].mean()
            kelly_pct = max(0, (wr * odd_media - 1) / (odd_media - 1)) * 0.25
            for _, row in df.iterrows():
                if banca <= 0: break
                valor = banca * kelly_pct
                banca += valor * (row['odd'] - 1) if row['resultado'] == 'ganhou' else -valor
                curva.append(banca)
        elif nome == 'fibonacci':
            fib = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
            idx = 0
            base = bi * 0.01
            for _, row in df.iterrows():
                if banca <= 0: break
                valor = min(base * fib[idx], banca)
                if row['resultado'] == 'ganhou':
                    banca += valor * (row['odd'] - 1)
                    idx = max(0, idx - 2)
                else:
                    banca -= valor
                    idx = min(idx + 1, len(fib) - 1)
                curva.append(banca)
        
        curva_arr = np.array(curva)
        peak = np.maximum.accumulate(curva_arr)
        max_dd = np.min((curva_arr - peak) / peak * 100)
        return {'curva': curva, 'banca_final': curva[-1], 'roi': ((curva[-1] - bi) / bi) * 100, 'max_dd': max_dd}

# ============================================
# GRÁFICOS
# ============================================

def grafico_evolucao(engine):
    df = engine.get_dataframe()
    if df.empty: return None
    bi = engine.dados['banca_inicial']
    df['saldo'] = bi + df['lucro'].cumsum()
    df['peak'] = df['saldo'].cummax()
    df['dd'] = ((df['saldo'] - df['peak']) / df['peak']) * 100
    
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.25, 0.25],
                       vertical_spacing=0.05, subplot_titles=('💰 Evolução da Banca', '📉 Drawdown %', '📊 Retornos'))
    fig.add_trace(go.Scatter(x=df['data'], y=df['saldo'], mode='lines', line=dict(color='#10b981', width=2.5),
                            name='Banca', fill='tozeroy', fillcolor='rgba(16, 185, 129, 0.15)'), row=1, col=1)
    fig.add_hline(y=bi, line_dash="dash", line_color="#64748b", row=1, col=1)
    fig.add_trace(go.Scatter(x=df['data'], y=df['dd'], mode='lines', line=dict(color='#ef4444', width=2),
                            name='DD', fill='tozeroy', fillcolor='rgba(239, 68, 68, 0.25)'), row=2, col=1)
    cores = ['#10b981' if x >= 0 else '#ef4444' for x in df['lucro']]
    fig.add_trace(go.Bar(x=df['data'], y=df['lucro'], marker_color=cores, name='Retorno'), row=3, col=1)
    fig.update_layout(template='plotly_dark', height=500, paper_bgcolor='rgba(0,0,0,0)',
                     plot_bgcolor='rgba(0,0,0,0)', showlegend=False, margin=dict(l=0, r=0, t=30, b=0))
    return fig

def grafico_monte_carlo(resultados, bi):
    if not resultados: return None
    fig = go.Figure()
    for curva in resultados[:100]:
        fig.add_trace(go.Scatter(y=curva, mode='lines', line=dict(color='#6366f1', width=0.5), opacity=0.1, showlegend=False))
    max_len = max(len(r) for r in resultados)
    media = [np.mean([r[i] for r in resultados if i < len(r)]) for i in range(max_len)]
    p5 = [np.percentile([r[i] for r in resultados if i < len(r)], 5) for i in range(max_len)]
    p95 = [np.percentile([r[i] for r in resultados if i < len(r)], 95) for i in range(max_len)]
    fig.add_trace(go.Scatter(y=p95, mode='lines', line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(y=p5, mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(16, 185, 129, 0.2)', name='5%-95%'))
    fig.add_trace(go.Scatter(y=media, mode='lines', line=dict(color='#fbbf24', width=3), name='Média'))
    fig.add_hline(y=bi, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(title="🎲 Monte Carlo", template='plotly_dark', height=350,
                     paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

def grafico_heatmap(engine):
    df = engine.get_dataframe()
    if df.empty or len(df) < 20: return None
    df['hora'] = df['data'].dt.hour
    df['dia'] = df['data'].dt.dayofweek
    pivot = df.pivot_table(values='lucro', index='dia', columns='hora', aggfunc='sum')
    fig = px.imshow(pivot, color_continuous_scale='RdYlGn', aspect='auto',
                    title="🗺️ Heatmap: Lucro por Dia e Hora", template='plotly_dark')
    fig.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

def grafico_importancia_ml(features):
    if not features: return None
    df_fi = pd.DataFrame(list(features.items()), columns=['Feature', 'Importância']).sort_values('Importância')
    fig = px.bar(df_fi, x='Importância', y='Feature', orientation='h',
                 title="🤖 ML: Importância das Features", template='plotly_dark',
                 color='Importância', color_continuous_scale='Viridis')
    fig.update_layout(height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

def grafico_backtest(resultados):
    if not resultados: return None
    fig = go.Figure()
    cores = {'flat': '#10b981', 'martingale': '#f59e0b', 'kelly': '#3b82f6', 'fibonacci': '#8b5cf6'}
    for nome, res in resultados.items():
        if res:
            fig.add_trace(go.Scatter(y=res['curva'], mode='lines',
                                    line=dict(color=cores.get(nome, '#fff'), width=2),
                                    name=f"{nome.upper()} ({res['roi']:.1f}%)"))
    fig.update_layout(title="📈 Backtesting", template='plotly_dark', height=350,
                     paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

def grafico_bancas(engine):
    if not engine.dados.get('bancas_jogo'): return None
    jogos, lucros = [], []
    for jogo, dados in engine.dados['bancas_jogo'].items():
        if dados.get('apostas'):
            lucros.append(sum(a['lucro'] for a in dados['apostas']))
            jogos.append(jogo)
    if not jogos: return None
    cores = ['#10b981' if x >= 0 else '#ef4444' for x in lucros]
    fig = go.Figure(go.Bar(x=jogos, y=lucros, marker_color=cores))
    fig.update_layout(title="💰 Lucro por Jogo", template='plotly_dark', height=250,
                     paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# ============================================
# SEÇÕES DO APP
# ============================================

def secao_tutorial():
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📚 Tutorial Completo</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Bem-vindo ao **Projeto Slots**! Esta plataforma completa te ajuda a gerenciar 
    sua banca de apostas com inteligência artificial e análise estatística.
    """)
    
    with st.expander("🎯 Passo 1: Configurar sua Banca", expanded=True):
        st.markdown("""
        <div class="step-box">
        <b>1.</b> Na barra lateral, clique em <span class="highlight">"⚙️ Configurações"</span><br>
        <b>2.</b> Escolha sua <span class="highlight">moeda</span> (R$, US$, €, £)<br>
        <b>3.</b> Defina o valor da sua <span class="highlight">banca inicial</span><br>
        <b>4.</b> Clique em <span class="highlight">"💾 Salvar"</span>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📝 Passo 2: Registrar Apostas"):
        st.markdown("""
        <div class="step-box">
        <b>1.</b> Preencha o <span class="highlight">valor da aposta</span><br>
        <b>2.</b> Digite a <span class="highlight">odd</span> (ex: 2.0 = 50% chance)<br>
        <b>3.</b> Selecione o <span class="highlight">resultado</span>: ganhou ou perdeu<br>
        <b>4.</b> Escolha o <span class="highlight">jogo</span><br>
        <b>5.</b> Clique em <span class="highlight">"✅ REGISTRAR APOSTA"</span>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📊 Passo 3: Analisar Dashboard"):
        st.markdown("""
        <div class="step-box">
        O dashboard mostra automaticamente:<br><br>
        • <span class="highlight">💰 Banca Atual</span>: Seu saldo em tempo real<br>
        • <span class="highlight">📈 Lucro Total</span>: Quanto ganhou ou perdeu<br>
        • <span class="highlight">🎯 Win Rate</span>: % de apostas ganhas<br>
        • <span class="highlight">⚡ Sharpe Ratio</span>: Qualidade do retorno<br>
        • <span class="highlight">📉 Max Drawdown</span>: Maior queda sofrida<br>
        • <span class="highlight">🔄 Profit Factor</span>: Eficiência das apostas
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("🤖 Passo 4: Usar Machine Learning"):
        st.markdown("""
        <div class="step-box">
        Com <b>20+ apostas</b>, use IA:<br><br>
        <b>1.</b> Vá na aba <span class="highlight">"🤖 ML & Value"</span><br>
        <b>2.</b> Clique em <span class="highlight">"🔮 TREINAR MODELO"</span><br>
        <b>3.</b> Veja a <span class="highlight">acurácia</span> e o que influencia seus resultados
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📈 Passo 5: Value Betting"):
        st.markdown("""
        <div class="step-box">
        Descubra apostas com <b>valor esperado positivo</b>:<br><br>
        <b>1.</b> Digite uma odd para analisar<br>
        <b>2.</b> O sistema compara com seu histórico<br>
        <b>3.</b> Receba: <span class="highlight">✅ VALUE BET</span>, <span class="highlight">⚠️ NEUTRO</span> ou <span class="highlight">❌ EVITAR</span>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("🎲 Passo 6: Simulação Monte Carlo"):
        st.markdown("""
        <div class="step-box">
        Simule <b>milhares de cenários futuros</b>:<br><br>
        <b>1.</b> Vá na aba <span class="highlight">"🎲 Monte Carlo"</span><br>
        <b>2.</b> Escolha simulações (100-3000) e estratégia<br>
        <b>3.</b> Veja probabilidade de lucro e bancarrota
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("📈 Passo 7: Backtesting"):
        st.markdown("""
        <div class="step-box">
        Compare estratégias no seu histórico:<br><br>
        • <span class="highlight">Flat</span>: Aposta fixa<br>
        • <span class="highlight">Martingale</span>: Dobra após perda<br>
        • <span class="highlight">Kelly</span>: Stake ótimo matemático<br>
        • <span class="highlight">Fibonacci</span>: Sequência para recuperar
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def secao_sobre():
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">ℹ️ Sobre o Projeto Slots</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 O que é?
    
    Plataforma **completa e profissional** para gestão de banca de apostas, 
    com inteligência artificial e análise estatística avançada.
    
    ---
    
    ### 🚀 Funcionalidades
    
    | Recurso | Descrição |
    |---------|-----------|
    | 📊 **Dashboard** | Visualização completa da evolução da banca |
    | 🤖 **Machine Learning** | IA que aprende com seus padrões |
    | 📈 **Value Betting** | Identifica apostas com vantagem |
    | 🎲 **Monte Carlo** | Simula milhares de cenários |
    | 📈 **Backtesting** | Compara 4 estratégias |
    | 🎯 **Metas** | Diária, semanal, mensal |
    | 🏆 **Conquistas** | Badges por marcos |
    | 💰 **Bancas por Jogo** | Controle separado |
    
    ---
    
    ### 📊 Entendendo as Métricas
    
    #### ROI (Return on Investment)
    Retorno sobre investimento.
    - **ROI > 0**: No lucro
    - **ROI > 50**: Excelente
    
    #### Win Rate
    Percentual de apostas ganhas.
    - **> 50%**: Acerta mais do que erra
    - **> 60%**: Excelente
    
    #### Sharpe Ratio
    Qualidade do retorno vs risco.
    - **> 1.0**: Bom
    - **> 1.5**: Excelente
    
    #### Profit Factor
    Relação ganhos/perdas.
    - **> 1.0**: Ganha mais do que perde
    - **> 1.5**: Excelente
    
    #### VaR 95%
    Perda máxima esperada com 95% de confiança.
    
    ---
    
    ### 🤖 Machine Learning
    
    Usa **Random Forest** para:
    1. Analisar seu histórico
    2. Identificar padrões
    3. Prever probabilidades
    4. Mostrar o que influencia resultados
    
    ---
    
    ### 📈 Value Betting
    
    Identifica apostas onde probabilidade real > probabilidade implícita.
    
    **Fórmula**: `Value = (Prob. Real × Odd - 1) × 100`
    
    ---
    
    ### 🛡️ Gestão de Risco
    
    - **Stop Loss**: Limite de perda
    - **Stop Win**: Limite de ganho
    - **Kelly**: Stake ótimo
    
    ---
    
    ### 💡 Dicas
    
    1. Registre TODAS as apostas
    2. Defina metas realistas
    3. Respeite o Stop Loss
    4. Use o Value Bet
    5. Analise o Heatmap
    6. Compare estratégias
    
    ---
    
    **Desenvolvido com ❤️ para apostadores profissionais**
    """)
    
    st.markdown('</div>', unsafe_allow_html=True)

def secao_dashboard_educacional():
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🎰 Dashboard Educacional - Slots</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Bem-vindo à seção educacional! Aqui você aprende sobre slots e análise de dados.
    """)
    
    # Conteúdo educacional de exemplo
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 O que são Slots?")
        st.markdown("""
        Slots são jogos de cassino com rolos giratórios. 
        Cada combinação de símbolos tem um pagamento diferente.
        
        **Conceitos importantes:**
        - **RTP**: Return to Player (retorno ao jogador)
        - **Volatilidade**: Frequência e tamanho dos pagamentos
        - **Hit Frequency**: Frequência de ganhos
        """)
    
    with col2:
        st.markdown("### 🎯 Estratégias")
        st.markdown("""
        **Gestão de banca é essencial!**
        
        - Nunca aposte mais do que pode perder
        - Defina limites de perda e ganho
        - Use estratégias como Flat ou Kelly
        - Acompanhe seus resultados
        """)
    
    # Gráfico educacional
    st.markdown("---")
    st.markdown("### 📈 Exemplo: Simulação de 1000 giros")
    
    np.random.seed(42)
    resultados = np.random.choice([-1, 1], size=1000, p=[0.55, 0.45])
    saldo = 1000 + np.cumsum(resultados * 10)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=saldo, mode='lines', line=dict(color='#10b981', width=2),
                            name='Saldo', fill='tozeroy', fillcolor='rgba(16, 185, 129, 0.1)'))
    fig.add_hline(y=1000, line_dash="dash", line_color="gray", annotation_text="Banca Inicial")
    fig.update_layout(title="Simulação de 1000 giros (R$ 10 por aposta)",
                     template='plotly_dark', height=300,
                     paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================
# APLICAÇÃO PRINCIPAL
# ============================================

def main():
    if 'engine' not in st.session_state:
        st.session_state.engine = BankrollEngine()
    
    engine = st.session_state.engine
    m = engine.metricas()
    moeda = engine.dados['moeda']
    
    # SIDEBAR
    with st.sidebar:
        st.markdown("# 🎰 Projeto Slots")
        st.markdown("*Plataforma Completa*")
        st.markdown("---")
        
        with st.expander("⚙️ Configurações", expanded=True):
            engine.dados['moeda'] = st.selectbox("Moeda", ["R$", "US$", "€", "£"])
            engine.dados['banca_inicial'] = st.number_input("Banca Inicial", 0.0, value=float(engine.dados['banca_inicial']), step=100.0)
            engine.salvar()
        
        with st.expander("🚨 Gestão de Risco"):
            engine.dados['config']['stop_loss'] = st.slider("Stop Loss %", 5, 50, engine.dados['config']['stop_loss'])
            engine.dados['config']['stop_win'] = st.slider("Stop Win %", 10, 200, engine.dados['config']['stop_win'])
            engine.dados['config']['aposta_max_pct'] = st.slider("Aposta Máx %", 1, 20, engine.dados['config']['aposta_max_pct'])
            engine.salvar()
        
        with st.expander("🎯 Metas"):
            engine.dados['metas']['diaria'] = st.number_input("Meta Diária", 0.0, value=float(engine.dados['metas']['diaria']))
            engine.salvar()
        
        with st.expander("📤 Exportar"):
            if engine.dados['apostas']:
                df = engine.get_dataframe()
                st.download_button("⬇️ CSV", df.to_csv(index=False), "bankroll.csv", use_container_width=True)
    
    # HEADER
    st.markdown("# 🎰 Projeto Slots - Plataforma Completa")
    st.markdown("*Dashboard Educacional + Gestão de Banca Profissional*")
    
    # CONQUISTAS
    conquistas = engine.dados.get('conquistas', [])
    if conquistas:
        st.markdown("### 🏆 Conquistas")
        cols = st.columns(len(conquistas))
        for i, c in enumerate(conquistas):
            cols[i].markdown(f"**{c}**")
        st.markdown("---")
    
    # TABS PRINCIPAIS
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "🎰 Educacional", "💰 Banca", "🤖 ML & Value", "🎲 Monte Carlo", "📈 Backtesting", "📋 Histórico", "📚 Tutorial", "ℹ️ Sobre"
    ])
    
    # TAB 1 - EDUCACIONAL
    with tab1:
        secao_dashboard_educacional()
    
    # TAB 2 - BANCA
    with tab2:
        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">💰 Gestão de Banca</p>', unsafe_allow_html=True)
        
        # KPIs
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("💰 Banca", f"{moeda} {m['banca_atual']:.0f}")
        c2.metric("📈 Lucro", f"{moeda} {m['lucro']:.0f}", f"{m['roi']:.1f}%")
        c3.metric("🎯 Win Rate", f"{m['win_rate']:.1f}%")
        c4.metric("⚡ Sharpe", f"{m['sharpe']:.2f}")
        c5.metric("📉 Max DD", f"{moeda} {m['max_dd']:.0f}")
        c6.metric("🔄 Profit Factor", f"{m['profit_factor']:.2f}")
        
        # Progresso meta
        df = engine.get_dataframe()
        if not df.empty:
            hoje = datetime.now().date()
            lucro_hoje = df[df['data'].dt.date == hoje]['lucro'].sum()
            meta_diaria = engine.dados.get('metas', {}).get('diaria', 50)
            if meta_diaria > 0:
                progresso = min(100, (lucro_hoje / meta_diaria) * 100)
                st.progress(progresso / 100, text=f"📅 Meta Diária: {moeda} {lucro_hoje:.0f} / {moeda} {meta_diaria:.0f} ({progresso:.0f}%)")
        
        st.markdown("---")
        
        # Registro de aposta
        st.subheader("📝 Registrar Aposta")
        c1, c2, c3, c4 = st.columns(4)
        with c1: valor = st.number_input("Valor", 0.0, value=20.0, step=5.0)
        with c2: odd = st.number_input("Odd", 1.01, value=2.0, step=0.1)
        with c3: resultado = st.selectbox("Resultado", ["ganhou", "perdeu"])
        with c4: jogo = st.selectbox("Jogo", ["Slots", "Roleta", "Crash", "Miner", "Esportes", "Outro"])
        
        if st.button("✅ REGISTRAR APOSTA", type="primary", use_container_width=True):
            if valor > m['banca_atual'] * engine.dados['config']['aposta_max_pct'] / 100:
                st.warning(f"⚠️ Limite: {moeda} {m['banca_atual'] * engine.dados['config']['aposta_max_pct'] / 100:.2f}")
            else:
                engine.adicionar_aposta(valor, odd, resultado, jogo)
                st.success("✅ Registrada!")
                st.rerun()
        
        # Gráficos
        if not df.empty:
            st.plotly_chart(grafico_evolucao(engine), use_container_width=True)
            c1, c2 = st.columns(2)
            with c1: st.plotly_chart(grafico_heatmap(engine), use_container_width=True)
            with c2: st.plotly_chart(grafico_bancas(engine), use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TAB 3 - ML & VALUE
    with tab3:
        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🤖 Machine Learning & Value Betting</p>', unsafe_allow_html=True)
        
        if len(engine.dados['apostas']) >= 20:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### 🧠 Previsão ML")
                odd_ml = st.number_input("Odd para prever", 1.01, value=2.0, step=0.1)
                if st.button("🔮 TREINAR E PREVER", use_container_width=True):
                    ml = MLEngine(engine)
                    resultado = ml.treinar()
                    if resultado:
                        prob = ml.prever(odd_ml)
                        st.success(f"Acurácia: {resultado['accuracy']:.1f}%")
                        st.info(f"Previsão para odd {odd_ml}: **{prob:.1f}%** de chance")
                        st.plotly_chart(grafico_importancia_ml(resultado['features']), use_container_width=True)
            
            with c2:
                st.markdown("### 📈 Value Bet")
                odd_vb = st.number_input("Odd para analisar", 1.01, value=2.0, step=0.1)
                if st.button("🔍 ANALISAR VALUE", use_container_width=True):
                    vb = ValueBetEngine(engine)
                    analise = vb.analisar(odd_vb)
                    if analise:
                        st.metric("Prob. Implícita", f"{analise['prob_implicita']:.1f}%")
                        st.metric("Prob. Real", f"{analise['prob_real']:.1f}%")
                        st.metric("Value", f"{analise['value']:.1f}%")
                        st.metric("Kelly", f"{analise['kelly']:.1f}%")
                        if analise['recomendacao'] == 'VALUE BET':
                            st.success(f"✅ {analise['recomendacao']}")
                        elif analise['recomendacao'] == 'NEUTRO':
                            st.warning(f"⚠️ {analise['recomendacao']}")
                        else:
                            st.error(f"❌ {analise['recomendacao']}")
        else:
            st.info("📊 Precisa de pelo menos 20 apostas para usar ML e Value Betting")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TAB 4 - MONTE CARLO
    with tab4:
        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🎲 Simulação Monte Carlo</p>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        with c1: n_sim = st.slider("Simulações", 100, 3000, 1000, 100)
        with c2: n_ap = st.slider("Apostas/cenário", 100, 1000, 500, 50)
        with c3: estrat = st.selectbox("Estratégia", ["flat", "kelly", "martingale"])
        
        if st.button("🚀 SIMULAR", type="primary", use_container_width=True):
            mc = MonteCarloEngine(engine)
            with st.spinner("Simulando..."):
                resultados = mc.simular(n_sim, n_ap, estrat)
            if resultados:
                bi = engine.dados['banca_inicial']
                st.plotly_chart(grafico_monte_carlo(resultados, bi), use_container_width=True)
                analise = mc.analise(resultados)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Prob. Lucro", f"{analise['prob_lucro']:.1f}%")
                c2.metric("Prob. Bancarrota", f"{analise['prob_bancarrota']:.1f}%")
                c3.metric("Banca Média", f"{moeda} {analise['banca_media']:.0f}")
                c4.metric("Pior Caso", f"{moeda} {analise['pior']:.0f}")
            else:
                st.warning("Precisa de pelo menos 10 apostas")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TAB 5 - BACKTESTING
    with tab5:
        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📈 Backtesting de Estratégias</p>', unsafe_allow_html=True)
        
        st.markdown("""
        Compare diferentes estratégias no seu histórico:
        - **Flat**: Aposta fixa sempre o mesmo valor
        - **Martingale**: Dobra a aposta após perda
        - **Kelly**: Calcula o stake ótimo matematicamente
        - **Fibonacci**: Sequência para recuperar perdas
        """)
        
        if st.button("🔄 EXECUTAR BACKTEST", type="primary", use_container_width=True):
            bt = BacktestEngine(engine)
            resultados = {
                'flat': bt.testar('flat', {'stake_pct': 2}),
                'martingale': bt.testar('martingale', {'stake_pct': 1, 'mult': 2}),
                'kelly': bt.testar('kelly'),
                'fibonacci': bt.testar('fibonacci')
            }
            if all(v is not None for v in resultados.values()):
                st.plotly_chart(grafico_backtest(resultados), use_container_width=True)
                df_bt = pd.DataFrame([
                    {'Estratégia': k.upper(), 'Banca Final': f"{moeda} {v['banca_final']:.2f}",
                     'ROI': f"{v['roi']:.1f}%", 'Max DD': f"{v['max_dd']:.1f}%"}
                    for k, v in resultados.items()
                ])
                st.dataframe(df_bt, use_container_width=True, hide_index=True)
            else:
                st.warning("Precisa de pelo menos 1 aposta")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TAB 6 - HISTÓRICO
    with tab6:
        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📋 Histórico de Apostas</p>', unsafe_allow_html=True)
        
        if not df.empty:
            df['data'] = df['data'].dt.strftime('%d/%m/%Y %H:%M')
            df = df.sort_values('data', ascending=False)
            st.dataframe(df[['data','jogo','valor','odd','resultado','lucro']], use_container_width=True, hide_index=True)
        else:
            st.info("📭 Nenhuma aposta registrada")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TAB 7 - TUTORIAL
    with tab7:
        secao_tutorial()
    
    # TAB 8 - SOBRE
    with tab8:
        secao_sobre()

if __name__ == "__main__":
    main()