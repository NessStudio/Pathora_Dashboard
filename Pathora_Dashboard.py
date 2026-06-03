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

# PAGE CONFIG
st.set_page_config(
    page_title="Path'Ora - EDA Dashboard",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# GLOBAL CSS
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

.insight {
    background: #0d1f3c;
    border-left: 3px solid #38bdf8;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin-top: 10px;
}
.insight p { font-size: 0.85rem; color: #7dd3fc !important; margin: 0; line-height: 1.6; }
.insight strong { color: #bae6fd !important; }

.divider { border: none; border-top: 1px solid #1a2744; margin: 24px 0; }
</style>
""", unsafe_allow_html=True)

# CONSTANTS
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
EDU_ORDER = ['Tidak Ada','Associate/Diploma','Bachelor','Master','PhD']
EDU_COLORS = ['#334155','#1e3a5f','#1d4ed8','#2563eb','#38bdf8']

PALETTE = ['#38bdf8', '#34d399', '#6366f1', '#fbbf24', '#fb7185', '#a78bfa', '#2dd4bf', '#f97316', '#84cc16']
LAYOUT = dict(
    paper_bgcolor='#0b1120', plot_bgcolor='#0b1120',
    font=dict(color='#94a3b8', family='DM Sans'),
    margin=dict(l=12, r=12, t=36, b=12),
    xaxis=dict(gridcolor='#0f2035', zerolinecolor='#0f2035'),
    yaxis=dict(gridcolor='#0f2035', zerolinecolor='#0f2035'),
)

# DATA LOADING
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
        if re.search(r'ph\.?d|doctorate', t): return 4
        if re.search(r'master|m\.s\.|m\.a\.|mba', t): return 3
        if re.search(r'bachelor|b\.s\.|b\.a\.|undergraduate', t): return 2
        if re.search(r'associate|diploma', t): return 1
        return 0
        
    def edu_lbl(l): return {0:'Tidak Ada',1:'Associate/Diploma',2:'Bachelor',3:'Master',4:'PhD'}[l]
    def max_exp(t): return max((int(x) for x in re.findall(r'(\d+)[+]?\s+year[s]?\s+(?:of\s+)?experience',t)), default=0)
    def has_cert(t): return int(bool(re.search(r'certif', t)))
    def cnt_tech(t): return sum(1 for s in TECH_SKILLS if re.search(s, t))
    def cnt_soft(t): return sum(1 for s in SOFT_SKILLS if re.search(s, t))

    df['edu_level'] = df['resume_lower'].apply(edu_level)
    df['edu_label'] = df['edu_level'].apply(edu_lbl)
    df['years_experience'] = df['resume_lower'].apply(max_exp)
    df['has_cert'] = df['resume_lower'].apply(has_cert)
    df['tech_skill_count'] = df['resume_lower'].apply(cnt_tech)
    df['soft_skill_count'] = df['resume_lower'].apply(cnt_soft)

    meta = {
        'raw_rows' : len(df_raw),
        'clean_rows' : len(df),
        'removed' : removed,
        'missing' : int(df_raw.isnull().sum().sum()),
        'duplicates' : int(df_raw.duplicated().sum()),
        'n_cat' : df['Category'].nunique(),
    }
    return df_raw, df, meta

with st.spinner("Memuat dataset..."):
    df_raw, df, meta = load_data()

# SIDEBAR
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
            File Resume.csv<br>
            Total {meta['clean_rows']:,} resume bersih<br>
            Total {meta['n_cat']} kategori pekerjaan<br>
            Fitur 7 kolom tambahan
        </div>
    </div>
    """, unsafe_allow_html=True)

# HERO & KPI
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

# PAGE 1 - INSIGHT DATASET UMUM
if page == "📊 Insight Dataset Umum":
    st.markdown("""
    <div class='sec-head'>
        <div class='sec-icon'>📊</div>
        <div><div class='sec-title'>Distribusi Demografi dan Fitur Ekstraksi</div>
        <div class='sec-desc'>Menganalisis sebaran kategori, pendidikan, sertifikasi, dan pengalaman kandidat</div></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        # VISUALISASI 1: Bar Chart Distribusi Kategori
        cat_counts = df['Category'].value_counts().reset_index()
        cat_counts.columns = ['Category','Count']
        fig_bar = go.Figure(go.Bar(
            x=cat_counts['Count'],
            y=cat_counts['Category'],
            orientation='h',
            marker=dict(
                color=cat_counts['Count'],
                colorscale=[[0,'#1e3a5f'],[1,'#38bdf8']],
            ),
            text=cat_counts['Count'],
            textposition='outside', textfont_size=10,
        ))
        fig_bar.update_layout(
            LAYOUT, height=450,
            xaxis=dict(gridcolor='#0f2035', title='Jumlah Resume', range=[0, 160]),
            yaxis=dict(autorange='reversed', title=None, tickfont_size=9),
            title='1. Jumlah Resume per Kategori Pekerjaan',
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # VISUALISASI 2: Donut Chart Pendidikan
        edu_counts = df['edu_label'].value_counts().reindex(EDU_ORDER).fillna(0)
        fig_edu_pie = px.pie(
            values=edu_counts.values,
            names=EDU_ORDER,
            color_discrete_sequence=PALETTE,
            hole=0.5
        )
        fig_edu_pie.update_traces(textinfo='label+percent', textfont_size=10)
        fig_edu_pie.update_layout(LAYOUT, height=350, title='2. Komposisi Tingkat Pendidikan Terdeteksi', showlegend=False)
        st.plotly_chart(fig_edu_pie, use_container_width=True)

        # VISUALISASI 3: Pie Chart Sertifikasi
        cert_vals = df['has_cert'].value_counts()
        fig_cert = go.Figure(go.Pie(
            labels=['Memiliki Sertifikasi','Tidak Ditemukan'],
            values=[cert_vals.get(1,0), cert_vals.get(0,0)],
            hole=0.4,
            marker_colors=['#fbbf24', '#1e3a5f'],
            textinfo='label+percent',
        ))
        fig_cert.update_layout(LAYOUT, height=300, title='3. Rasio Kepemilikan Sertifikasi Profesional', showlegend=False)
        st.plotly_chart(fig_cert, use_container_width=True)

    with col2:
        # VISUALISASI 4: Treemap Kategori Pekerjaan
        fig_tree = px.treemap(
            cat_counts, path=['Category'], values='Count',
            color='Count', color_continuous_scale=[[0,'#1e3a5f'],[1,'#6366f1']]
        )
        fig_tree.update_layout(LAYOUT, height=450, title='4. Hierarki Proporsi Kategori Pekerjaan')
        st.plotly_chart(fig_tree, use_container_width=True)

        # VISUALISASI 5: Histogram Tahun Pengalaman
        fig_exp = go.Figure(go.Histogram(
            x=df[df['years_experience']>0]['years_experience'],
            nbinsx=20, marker_color='#34d399',
            marker_line_color='#060a10', marker_line_width=1,
        ))
        pct_no_exp = (df['years_experience']==0).mean()*100
        fig_exp.update_layout(
            LAYOUT, height=350,
            title=f'5. Distribusi Tahun Pengalaman (Terdeteksi pada {100-pct_no_exp:.1f}% data)',
            xaxis=dict(title='Tahun', gridcolor='#0f2035'),
            yaxis=dict(title='Frekuensi', gridcolor='#0f2035')
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        # VISUALISASI 6: Stacked Bar Kategori vs Pendidikan
        cross_tab = pd.crosstab(df['Category'], df['edu_label'])[EDU_ORDER]
        top_cats_edu = cat_counts.head(10)['Category'].tolist()
        cross_tab_top = cross_tab.loc[top_cats_edu]
        
        fig_stack = go.Figure()
        for i, edu in enumerate(EDU_ORDER):
            fig_stack.add_trace(go.Bar(
                y=cross_tab_top.index, x=cross_tab_top[edu],
                name=edu, orientation='h', marker_color=EDU_COLORS[i]
            ))
        fig_stack.update_layout(
            LAYOUT, barmode='stack', height=300,
            title='6. Komposisi Pendidikan pada 10 Kategori Teratas',
            yaxis=dict(autorange='reversed', tickfont_size=9),
            xaxis=dict(title='Jumlah Resume', gridcolor='#0f2035'),
            legend=dict(orientation='h', y=-0.2, font_size=9)
        )
        st.plotly_chart(fig_stack, use_container_width=True)

    st.markdown("""
    <div class='insight'>
    <p>💡 <strong>Kesimpulan Data Umum:</strong> Distribusi dataset sangat seimbang dengan proporsi mayoritas kategori berada pada angka 100 hingga 120 resume, sehingga sangat menguntungkan untuk menghindari bias pada model klasifikasi (Visualisasi 1 dan 4). Pada fitur ekstraksi, tingkat pendidikan Master dan Bachelor paling mendominasi (Visualisasi 2), dan hanya sekitar 12 persen kandidat yang menuliskan tahun pengalaman dalam format angka spesifik yang dapat diekstrak (Visualisasi 5).</p>
    </div>
    """, unsafe_allow_html=True)


# PAGE 2 - ANALISIS TEKS & NLP
elif page == "🧠 Analisis Teks & NLP":
    st.markdown("""<div class='sec-head'><div class='sec-icon'>📝</div>
    <div><div class='sec-title'>Karakteristik Token Teks dan Pemetaan Kata Kunci</div>
    <div class='sec-desc'>Analisis komprehensif panjang dokumen dan term frequency untuk parameter NLP</div>
    </div></div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # VISUALISASI 1: Boxplot Panjang Token
        order_wc = df.groupby('Category')['word_count'].median().sort_values(ascending=False).index
        fig_box = go.Figure()
        for i, cat in enumerate(order_wc[:12]): 
            sub = df[df['Category']==cat]
            fig_box.add_trace(go.Box(
                y=sub['word_count'], name=cat,
                marker_color=PALETTE[i % len(PALETTE)],
                line_color=PALETTE[i % len(PALETTE)],
                boxpoints='outliers', marker=dict(size=3, opacity=0.5),
            ))
        fig_box.update_layout(
            LAYOUT, height=450,
            title='1. Sebaran Panjang Kata per Kategori (Deteksi Outlier Teks)',
            xaxis=dict(tickangle=-40, tickfont_size=9, title=None),
            yaxis=dict(title='Jumlah Kata', gridcolor='#0f2035'),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

        # VISUALISASI 2: Scatter Plot Kata vs Karakter
        sample = df.sample(min(600, len(df)), random_state=42)
        fig_sc = px.scatter(
            sample, x='word_count', y='char_count', color='Category',
            opacity=0.7, color_discrete_sequence=PALETTE,
            title='2. Korelasi Linier Jumlah Kata vs Karakter (Sample 600)',
        )
        fig_sc.update_layout(LAYOUT, height=350,
                             xaxis_title='Jumlah Kata', yaxis_title='Jumlah Karakter',
                             showlegend=False)
        st.plotly_chart(fig_sc, use_container_width=True)

        # VISUALISASI 3: Radar Chart Profil Teks
        top6 = df['Category'].value_counts().head(6).index.tolist()
        radar_feats  = ['tech_skill_count','soft_skill_count','edu_level','has_cert','word_count']
        radar_labels = ['Tech Skill','Soft Skill','Edu Level','Sertifikasi','Word Count']
        
        f_min = df[radar_feats].min()
        f_max = df[radar_feats].max()
        fig_radar = go.Figure()
        for i, cat in enumerate(top6):
            sub_avg = df[df['Category']==cat][radar_feats].mean()
            norm = ((sub_avg - f_min) / (f_max - f_min + 1e-9)).tolist()
            vals = norm + [norm[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=radar_labels + [radar_labels[0]],
                fill='toself', name=cat, line_color=PALETTE[i], opacity=0.8,
            ))
        fig_radar.update_layout(
            LAYOUT, height=450,
            title='3. Profil Rata-rata Fitur Teks Lintas Kategori (Normalisasi)',
            polar=dict(
                bgcolor='#060a10',
                radialaxis=dict(gridcolor='#1a2744', tickfont_size=8, range=[0,1], showticklabels=False),
                angularaxis=dict(gridcolor='#1a2744', tickfont_size=10, color='#94a3b8'),
            ),
            legend=dict(orientation='h', y=-0.2, font_size=9)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col2:
        # VISUALISASI 4: Violin Plot Densitas Total
        fig_vio = go.Figure(go.Violin(
            y=df['word_count'], box_visible=True, line_color='#38bdf8',
            meanline_visible=True, points='outliers',
            marker=dict(size=3, opacity=0.4),
        ))
        fig_vio.update_layout(LAYOUT, height=450,
                              title='4. Densitas Keseluruhan Panjang Token Teks',
                              yaxis_title='Jumlah Kata', xaxis_title=None)
        st.plotly_chart(fig_vio, use_container_width=True)

        # VISUALISASI 5: Bar Chart Frekuensi Keyword
        kw_pct = {label: round(df['resume_lower'].str.contains(kw, na=False).sum()/len(df)*100, 1) for kw, label in KEYWORDS.items()}
        kw_df2 = pd.Series(kw_pct).sort_values(ascending=True).reset_index()
        kw_df2.columns = ['Keyword','Pct']
        colors_kw = ['#38bdf8' if v >= 20 else '#4f46e5' for v in kw_df2['Pct']]
        
        fig_kw = go.Figure(go.Bar(
            x=kw_df2['Pct'], y=kw_df2['Keyword'], orientation='h',
            marker_color=colors_kw, text=[f'{v}%' for v in kw_df2['Pct']],
            textposition='outside',
        ))
        fig_kw.update_layout(
            LAYOUT, height=350,
            title='5. Frekuensi Kemunculan Keyword pada Total Resume',
            xaxis=dict(range=[0,115], title='Persentase (%)', gridcolor='#0f2035'), yaxis_title=None,
        )
        st.plotly_chart(fig_kw, use_container_width=True)

        # VISUALISASI 6: Heatmap Konsentrasi Keyword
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
            text=hm_text, texttemplate='%{text}', textfont_size=9, hoverongaps=False,
        ))
        fig_hm.update_layout(
            LAYOUT, height=450,
            title='6. Heatmap Konsentrasi Keyword per Kategori',
            xaxis=dict(tickangle=-35, tickfont_size=9, title=None),
            yaxis=dict(title=None, autorange='reversed'),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("""
    <div class='insight'>
    <p>💡 <strong>Insight Analisis Teks NLP:</strong> Berdasarkan Visualisasi 1 dan 4, rentang panjang token teks memiliki ekor kanan yang panjang, mengindikasikan keberadaan resume yang memuat informasi berlebih. Metrik ini krusial untuk menetapkan parameter batas token sequence maksimal (padding size) dalam arsitektur deep learning NLP. Selanjutnya pada Visualisasi 5 dan 6, kemunculan kata Management mendominasi di atas 85 persen pada hampir seluruh kelas. Karakteristik distribusi kata yang merata ini membuatnya bertindak sebagai noise (suara latar yang tidak menambah kekuatan prediktif kelas), sehingga sangat direkomendasikan untuk memasukkan kata tersebut ke dalam custom stopword list saat prapemrosesan vektorisasi data.</p>
    </div>
    """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
<div style='text-align:center;padding:20px 0 8px;color:#1e3a5f;font-size:0.75rem'>
    Path'Ora - Coding Camp 2026 powered by DBS Foundation - Tim CC26-PSU344 -
    Dataset: Kaggle Resume Dataset
</div>
""", unsafe_allow_html=True)
