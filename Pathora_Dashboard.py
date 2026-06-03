"""
Path'Ora - Dashboard Visualisasi & Insight
Preprocessing - EDA - Feature Engineering
Coding Camp 2026 | Tim CC26-PSU344
"""

import re, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ══════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Path'Ora - EDA Dashboard",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: #060a10 !important;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] {
    background: #0b1120 !important;
    border-right: 1px solid #1a2744 !important;
}
[data-testid="stSidebar"] * { color: #94a3b8 !important; }
[data-testid="stSidebarNav"] { display: none; }

h1, h2, h3, h4, h5 {
    font-family: 'Syne', sans-serif !important;
    color: #e2e8f0 !important;
}
p, span, label, div { color: #94a3b8; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0d1f3c 0%, #0a1628 50%, #060a10 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 32px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem; font-weight: 800;
    color: #f0f9ff !important;
    letter-spacing: -0.02em;
    margin: 0 0 6px 0;
}
.hero-sub {
    font-size: 0.9rem; color: #64748b !important;
    margin: 0;
}
.hero-tag {
    display: inline-block;
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.25);
    color: #38bdf8 !important;
    font-size: 0.72rem; font-weight: 600;
    padding: 3px 10px; border-radius: 20px;
    margin-right: 6px; margin-top: 12px;
    letter-spacing: 0.04em; text-transform: uppercase;
}

/* Section heading */
.sec-head {
    display: flex; align-items: center; gap: 10px;
    margin: 28px 0 14px 0;
}
.sec-icon {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, #1e3a5f, #0d1f3c);
    border: 1px solid #2563eb;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
}
.sec-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem; font-weight: 700;
    color: #e2e8f0 !important;
    margin: 0;
}
.sec-desc { font-size: 0.8rem; color: #475569 !important; margin: 0; }

/* KPI card */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }
.kpi-card {
    background: linear-gradient(145deg, #0d1f3c, #060a10);
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 20px 22px;
    position: relative; overflow: hidden;
    transition: border-color 0.2s;
}
.kpi-card:hover { border-color: #2563eb; }
.kpi-card::after {
    content: '';
    position: absolute; bottom: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #2563eb, #38bdf8);
}
.kpi-num {
    font-family: 'Syne', sans-serif;
    font-size: 2rem; font-weight: 800;
    color: #38bdf8 !important; line-height: 1;
}
.kpi-lbl { font-size: 0.78rem; color: #475569 !important; margin-top: 4px; }
.kpi-note { font-size: 0.72rem; color: #334155 !important; margin-top: 6px; }

/* Insight card */
.insight {
    background: #0d1f3c;
    border-left: 3px solid #38bdf8;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin-top: 10px;
}
.insight p { font-size: 0.85rem; color: #7dd3fc !important; margin: 0; line-height: 1.6; }
.insight strong { color: #bae6fd !important; }

/* Divider */
.divider { border: none; border-top: 1px solid #1a2744; margin: 24px 0; }

/* Sidebar nav override */
.nav-item {
    padding: 9px 14px; border-radius: 8px; cursor: pointer;
    font-size: 0.85rem; font-family: 'DM Sans', sans-serif;
    display: flex; align-items: center; gap: 8px;
    transition: background 0.15s;
    color: #64748b !important;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════
TECH_SKILLS = [
    'python','sql','java','javascript','excel','powerpoint','tableau',
    'machine learning','data analysis','cloud','aws','azure','docker',
    'react','angular','nodejs','tensorflow','pytorch','r programming',
    'hadoop','spark','nlp','deep learning','css','html','linux'
]
SOFT_SKILLS = [
    'leadership','management','communication','teamwork','collaboration',
    'problem.solving','analytical','creative','adaptab','time management',
    'presentation','negotiat','strategic','innovat'
]
KEYWORDS = {
    'excel':'Excel','communication':'Communication','management':'Management',
    'leadership':'Leadership','sql':'SQL','python':'Python',
    'java':'Java','javascript':'JavaScript','aws':'AWS',
    'machine learning':'Machine Learning','data analysis':'Data Analysis',
    'certif':'Certification','bachelor':'Bachelor Degree','master':'Master Degree'
}
EDU_ORDER  = ['Tidak Ada','Associate/Diploma','Bachelor','Master','PhD']
EDU_COLORS = ['#334155','#1e3a5f','#1d4ed8','#2563eb','#38bdf8']

# palette
C_BLUE   = '#38bdf8'
C_INDIGO = '#6366f1'
C_GREEN  = '#34d399'
C_AMBER  = '#fbbf24'
C_ROSE   = '#fb7185'
C_PURPLE = '#a78bfa'
C_TEAL   = '#2dd4bf'
PALETTE  = [C_BLUE, C_GREEN, C_INDIGO, C_AMBER, C_ROSE, C_PURPLE, C_TEAL,
            '#f97316','#84cc16','#e879f9','#22d3ee','#4ade80']

BG      = '#060a10'
CARD_BG = '#0b1120'
BORDER  = '#1e3a5f'

LAYOUT = dict(
    paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
    font=dict(color='#94a3b8', family='DM Sans'),
    margin=dict(l=12, r=12, t=36, b=12),
    xaxis=dict(gridcolor='#0f2035', zerolinecolor='#0f2035'),
    yaxis=dict(gridcolor='#0f2035', zerolinecolor='#0f2035'),
)

# ══════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data():
    df_raw = pd.read_csv("Resume.csv")

    df = df_raw.copy()
    df.dropna(subset=['Category', 'Resume_str'], inplace=True)
    if 'Resume_html' in df.columns:
        df.drop(columns=['Resume_html'], inplace=True)
        
    df['word_count'] = df['Resume_str'].str.split().str.len()
    removed = int((df['word_count'] < 50).sum())
    df = df[df['word_count'] >= 50].reset_index(drop=True)
    
    df['Resume_str'] = df['Resume_str'].str.replace(r'\s+', ' ', regex=True).str.strip()
    df['Category'] = df['Category'].astype(str).str.upper().str.strip()
    df = df[df['Category'] != '']
    
    df['resume_lower'] = df['Resume_str'].str.lower()
    df['char_count'] = df['Resume_str'].str.len()

    def edu_level(t):
        if re.search(r'ph\.?d|doctorate', t):            return 4
        if re.search(r'master|m\.s\.|m\.a\.|mba', t):   return 3
        if re.search(r'bachelor|b\.s\.|b\.a\.|undergraduate', t): return 2
        if re.search(r'associate|diploma', t):           return 1
        return 0
    def edu_lbl(l): return {0:'Tidak Ada',1:'Associate/Diploma',2:'Bachelor',3:'Master',4:'PhD'}[l]
    def max_exp(t): return max((int(x) for x in re.findall(r'(\d+)[+]?\s+year[s]?\s+(?:of\s+)?experience',t)), default=0)
    def has_cert(t): return int(bool(re.search(r'certif', t)))
    def cnt_tech(t): return sum(1 for s in TECH_SKILLS if re.search(s, t))
    def cnt_soft(t): return sum(1 for s in SOFT_SKILLS if re.search(s, t))

    df['edu_level']        = df['resume_lower'].apply(edu_level)
    df['edu_label']        = df['edu_level'].apply(edu_lbl)
    df['years_experience'] = df['resume_lower'].apply(max_exp)
    df['has_cert']         = df['resume_lower'].apply(has_cert)
    df['tech_skill_count'] = df['resume_lower'].apply(cnt_tech)
    df['soft_skill_count'] = df['resume_lower'].apply(cnt_soft)

    meta = {
        'raw_rows'   : len(df_raw),
        'clean_rows' : len(df),
        'removed'    : removed,
        'missing'    : int(df_raw.isnull().sum().sum()),
        'duplicates' : int(df_raw.duplicated().sum()),
        'n_cat'      : df['Category'].nunique(),
    }
    return df_raw, df, meta

with st.spinner("⏳ Memuat dataset..."):
    df_raw, df, meta = load_data()

# ══════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 16px'>
        <div style='font-size:2.8rem;line-height:1'>🧭</div>
        <div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:800;
                    color:#38bdf8!important;margin-top:6px;letter-spacing:-0.02em'>Path'Ora</div>
        <div style='font-size:0.7rem;color:#334155!important;margin-top:4px;letter-spacing:0.08em;
                    text-transform:uppercase'>EDA Dashboard</div>
    </div>
    <div style='border-top:1px solid #1a2744;margin:0 0 16px'></div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "menu",
        ["📊 Insight Dataset Umum",
         "🧠 Analisis Teks & NLP"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='border-top:1px solid #1a2744;margin:16px 0'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='background:#0d1f3c;border:1px solid #1e3a5f;border-radius:10px;padding:14px 16px'>
        <div style='font-size:0.7rem;color:#334155!important;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:8px'>Dataset Info</div>
        <div style='font-size:0.82rem;color:#475569!important;line-height:2'>
            📁 Resume.csv<br>
            📋 {meta['clean_rows']:,} resume bersih<br>
            🏷️ {meta['n_cat']} kategori pekerjaan<br>
            🧱 7 fitur direkayasa
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# HERO & KPI
# ══════════════════════════════════════════════════════
st.markdown(f"""
<div class='hero'>
    <div class='hero-title'>🧭 Path'Ora - Data Insight Dashboard</div>
    <div class='hero-sub'>Visualisasi lengkap pipeline Data Science: Preprocessing dan Feature Engineering</div>
    <span class='hero-tag'>Coding Camp 2026</span>
    <span class='hero-tag'>CC26-PSU344</span>
    <span class='hero-tag'>Future Ready Work & Economy</span>
    <span class='hero-tag'>{meta['clean_rows']:,} Resume - {meta['n_cat']} Kategori</span>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class='kpi-grid'>
    <div class='kpi-card'>
        <div class='kpi-num'>{meta['clean_rows']:,}</div>
        <div class='kpi-lbl'>Total Resume (Bersih)</div>
        <div class='kpi-note'>dari {meta['raw_rows']:,} data mentah</div>
    </div>
    <div class='kpi-card'>
        <div class='kpi-num'>{meta['n_cat']}</div>
        <div class='kpi-lbl'>Kategori Pekerjaan</div>
        <div class='kpi-note'>distribusi relatif seimbang</div>
    </div>
    <div class='kpi-card'>
        <div class='kpi-num'>{int(df['word_count'].mean()):,}</div>
        <div class='kpi-lbl'>Rata-rata Kata/Resume</div>
        <div class='kpi-note'>median {int(df['word_count'].median()):,} kata</div>
    </div>
    <div class='kpi-card'>
        <div class='kpi-num'>{df['has_cert'].mean()*100:.0f}%</div>
        <div class='kpi-lbl'>Resume Bersertifikasi</div>
        <div class='kpi-note'>{int(df['has_cert'].sum()):,} dari {meta['clean_rows']:,} resume</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 1 - INSIGHT DATASET UMUM
# ══════════════════════════════════════════════════════════════════
if page == "📊 General Dataset Insight":
    st.markdown("""
    <div class='sec-head'>
        <div class='sec-icon'>📊</div>
        <div><div class='sec-title'>Distribusi Kategori dan Fitur Pelamar</div>
        <div class='sec-desc'>Menganalisis sebaran jumlah resume dan tingkat pendidikan yang diekstrak</div></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        cat_counts = df['Category'].value_counts().reset_index()
        cat_counts.columns = ['Category','Count']
        cat_counts['Pct'] = (cat_counts['Count'] / cat_counts['Count'].sum() * 100).round(1)

        fig_bar = go.Figure(go.Bar(
            x=cat_counts['Count'],
            y=cat_counts['Category'],
            orientation='h',
            marker=dict(
                color=cat_counts['Count'],
                colorscale=[[0,'#1e3a5f'],[0.5,'#2563eb'],[1,'#38bdf8']],
                showscale=False,
            ),
            text=[f"{r['Count']} ({r['Pct']}%)" for _, r in cat_counts.iterrows()],
            textposition='outside', textfont_size=10,
        ))
        fig_bar.update_layout(
            LAYOUT, height=600,
            xaxis=dict(gridcolor='#0f2035', title='Jumlah Resume', range=[0, 160]),
            yaxis=dict(autorange='reversed', title=None),
            title='Jumlah Resume per Kategori Pekerjaan',
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        edu_counts = df['edu_label'].value_counts().reindex(EDU_ORDER).fillna(0)
        fig_edu = go.Figure(go.Bar(
            x=EDU_ORDER, y=edu_counts.values,
            marker_color=EDU_COLORS,
            text=[f'{int(v)}' for v in edu_counts.values],
            textposition='outside',
        ))
        fig_edu.update_layout(LAYOUT, height=300, title='Ekstraksi Tingkat Pendidikan',
                              xaxis=dict(tickfont_size=9, title=None),
                              yaxis=dict(title='Jumlah', gridcolor='#0f2035'))
        st.plotly_chart(fig_edu, use_container_width=True)

        cert_vals = df['has_cert'].value_counts()
        fig_cert = go.Figure(go.Pie(
            labels=['Ada Sertifikasi','Tidak Ada'],
            values=[cert_vals.get(1,0), cert_vals.get(0,0)],
            hole=0.55,
            marker_colors=[C_AMBER, '#1e3a5f'],
            textinfo='label+percent',
        ))
        fig_cert.update_layout(LAYOUT, height=280, title='Persentase Sertifikasi Pelamar',
                               showlegend=False)
        st.plotly_chart(fig_cert, use_container_width=True)

    st.markdown("""
    <div class='insight'>
    <p>💡 <strong>Kesimpulan Data Umum:</strong> Dataset memiliki sebaran kelas target yang sangat baik. Sebagian besar dari 24 kategori pekerjaan menampung 100 hingga 120 resume, hal ini sangat ideal untuk melatih model klasifikasi karena meminimalkan risiko ketidakseimbangan kelas. Ekstraksi pendidikan menunjukkan bahwa sebagian besar kandidat menuliskan kualifikasi Master atau Bachelor pada teks mereka.</p>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 2 - ANALISIS TEKS & NLP
# ══════════════════════════════════════════════════════════════════
elif page == "🧠 Insight For NLP":
    st.markdown("""<div class='sec-head'><div class='sec-icon'>📝</div>
    <div><div class='sec-title'>Karakteristik Teks dan Kata Kunci</div>
    <div class='sec-desc'>Analisis panjang token dan frekuensi kata kunci untuk pengembangan NLP</div>
    </div></div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        order_wc = df.groupby('Category')['word_count'].median().sort_values(ascending=False).index

        fig_box = go.Figure()
        for i, cat in enumerate(order_wc[:15]): 
            sub = df[df['Category']==cat]
            fig_box.add_trace(go.Box(
                y=sub['word_count'], name=cat,
                marker_color=PALETTE[i % len(PALETTE)],
                line_color=PALETTE[i % len(PALETTE)],
                boxpoints='outliers',
                marker=dict(size=3, opacity=0.5),
            ))
        fig_box.update_layout(
            LAYOUT, height=450,
            title='Sebaran Panjang Token Kata (Top 15 Kategori)',
            xaxis=dict(tickangle=-40, tickfont_size=9, title=None),
            yaxis=dict(title='Jumlah Kata', gridcolor='#0f2035'),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        sample = df.sample(min(500, len(df)), random_state=42)
        fig_sc = px.scatter(
            sample, x='word_count', y='char_count',
            color='Category', opacity=0.65,
            color_discrete_sequence=PALETTE,
            hover_data={'Category':True,'word_count':True,'char_count':True},
            title='Korelasi Panjang Kata vs Karakter (Sample 500)',
        )
        fig_sc.update_layout(LAYOUT, height=450,
                             xaxis_title='Jumlah Kata',
                             yaxis_title='Jumlah Karakter',
                             legend=dict(font_size=9, bgcolor=CARD_BG))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("""<div class='sec-head'><div class='sec-icon'>🔑</div>
    <div><div class='sec-title'>Frekuensi dan Pemetaan Kata Kunci Spesifik</div>
    </div></div>""", unsafe_allow_html=True)

    kw_pct = {
        label: round(df['resume_lower'].str.contains(kw, na=False).sum()/len(df)*100, 1)
        for kw, label in KEYWORDS.items()
    }
    kw_df2 = pd.Series(kw_pct).sort_values(ascending=True).reset_index()
    kw_df2.columns = ['Keyword','Pct']

    col3, col4 = st.columns([2, 3])

    with col3:
        colors_kw = [C_BLUE if v >= 20 else '#4f46e5' for v in kw_df2['Pct']]
        fig_kw = go.Figure(go.Bar(
            x=kw_df2['Pct'], y=kw_df2['Keyword'], orientation='h',
            marker_color=colors_kw,
            text=[f'{v}%' for v in kw_df2['Pct']],
            textposition='outside',
        ))
        fig_kw.update_layout(
            LAYOUT, height=420,
            title='Frekuensi Kemunculan Keyword Total',
            xaxis=dict(range=[0,115], title='Persentase (%)', gridcolor='#0f2035'),
            yaxis_title=None,
        )
        st.plotly_chart(fig_kw, use_container_width=True)

    with col4:
        all_cats = df['Category'].value_counts().index.tolist()
        kw_list  = list(KEYWORDS.items())
        hm_z, hm_text = [], []
        
        for kw, label in kw_list:
            row, row_txt = [], []
            for cat in all_cats[:12]: 
                sub = df[df['Category']==cat]
                pct = round(sub['resume_lower'].str.contains(kw, na=False).mean()*100, 0)
                row.append(pct); row_txt.append(f'{int(pct)}%')
            hm_z.append(row); hm_text.append(row_txt)

        fig_hm = go.Figure(go.Heatmap(
            z=hm_z, x=all_cats[:12], y=[l for _, l in kw_list],
            colorscale=[[0,'#060a10'],[0.3,'#1e3a5f'],[0.6,'#2563eb'],[1,'#38bdf8']],
            text=hm_text, texttemplate='%{text}', textfont_size=9,
            hoverongaps=False,
        ))
        fig_hm.update_layout(
            LAYOUT, height=420,
            title='Konsentrasi Keyword per Kategori (Top 12)',
            xaxis=dict(tickangle=-35, tickfont_size=9, title=None),
            yaxis=dict(title=None, autorange='reversed'),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("""
    <div class='insight'>
    <p>💡 <strong>Insight Analisis Teks NLP:</strong> Rentang jumlah token per kategori menunjukkan variansi yang tinggi. Kategori BPO dan Information Technology memiliki teks paling panjang. Informasi distribusi word count ini sangat berguna sebagai panduan dalam menentukan nilai batas sequence (padding atau truncation) saat teks dimasukkan ke dalam pemodelan NLP. Pada peta frekuensi keyword, kata dominan seperti Management berpotensi hanya menjadi sekumpulan derau (noise) sehingga perlu dievaluasi kembali apakah kata tersebut sebaiknya ditambahkan ke dalam daftar stopword sebelum proses klasifikasi dilakukan.</p>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════
st.markdown("""
<div style='text-align:center;padding:20px 0 8px;color:#1e3a5f;font-size:0.75rem'>
    Path'Ora - Coding Camp 2026 powered by DBS Foundation - Tim CC26-PSU344 -
    Dataset: Kaggle Resume Dataset
</div>
""", unsafe_allow_html=True)
