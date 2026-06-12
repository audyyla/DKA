import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Global CSS (Premium Glassmorphism & Gradient Dark Mode) ──────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

/* ── Base Dark Theme ── */
html, body, [class*='css'] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background: radial-gradient(circle at top left, #0f172a, #020617);
    color: #f1f5f9;
}
.main {
    background: radial-gradient(circle at top left, #0f172a, #020617);
}
section.main > div {
    padding-top: 0rem !important; /* Menaikkan judul/layout ke atas */
}

/* ── Hide Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Streamlit Widget Text Customization ── */
.stSlider p, .stSlider span, .stSlider label, div[data-testid="stMarkdownContainer"] p {
    color: #cbd5e1 !important;
}

/* ── Hero Header ── */
.hero-header {
    background: linear-gradient(135deg, rgba(30, 64, 175, 0.8) 0%, rgba(88, 28, 135, 0.8) 100%);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 24px 32px;
    border-radius: 24px;
    text-align: center;
    color: #ffffff;
    margin-top: 0px;
    margin-bottom: 24px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50px; right: -50px;
    width: 180px; height: 180px;
    background: rgba(255, 255, 255, 0.05);
    border-radius: 50%;
}
.hero-header h1 {
    font-size: 2.3rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
    background: linear-gradient(to right, #ffffff, #cbd5e1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-header p {
    font-size: 0.85rem;
    opacity: 0.8;
    margin: 0;
    font-weight: 400;
}

/* ── Section Label ── */
.section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
    background: linear-gradient(to right, #94a3b8, #64748b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── Glassmorphism Input Panel ── */
.input-panel {
    background: rgba(15, 23, 42, 0.45);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 20px;
    padding: 24px 28px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    margin-bottom: 22px;
}

/* ── Glassmorphism Result Card ── */
.result-card {
    background: rgba(15, 23, 42, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 22px 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    display: flex;
    align-items: center;
    gap: 18px;
    margin-bottom: 10px;
    transition: transform 0.3s ease, border-color 0.3s ease;
}
.result-card:hover {
    transform: translateY(-2px);
    border-color: rgba(255, 255, 255, 0.15);
}
.result-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 4px;
}
.result-value {
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1;
    margin-bottom: 8px;
    background: linear-gradient(to right, #ffffff, #e2e8f0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.badge {
    display: inline-flex;
    align-items: center;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 999px;
}
.badge-safe   { background: rgba(6, 78, 59, 0.6); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.2); }
.badge-danger { background: rgba(127, 29, 29, 0.6); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.2); }

/* ── Progress bar ── */
.prog-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 8px;
}
.prog-track {
    flex-grow: 1;
    background: rgba(255, 255, 255, 0.05);
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}
.prog-fill-blue   { background: linear-gradient(90deg, #3b82f6, #60a5fa); height: 100%; border-radius: 999px; }
.prog-fill-purple { background: linear-gradient(90deg, #8b5cf6, #a78bfa); height: 100%; border-radius: 999px; }
.prog-label { font-size: 0.7rem; color: #64748b; font-weight: 500; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(15, 23, 42, 0.45);
    backdrop-filter: blur(8px);
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 7px 16px;
    font-size: 0.82rem;
    font-weight: 500;
    color: #94a3b8;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #60a5fa !important;
    font-weight: 600;
    box-shadow: 0 1px 4px rgba(0,0,0,0.4);
}
div[data-testid="stTabContent"] { padding-top: 18px; }

/* ── Micro cards (fuzzy degrees) ── */
.mu-card {
    background: rgba(15, 23, 42, 0.45);
    backdrop-filter: blur(8px);
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    padding: 12px;
    text-align: center;
}
.mu-title {
    background: rgba(255, 255, 255, 0.06);
    border-radius: 7px;
    padding: 4px 6px;
    font-size: 0.72rem;
    font-weight: 700;
    color: #60a5fa;
    margin-bottom: 9px;
    border: 1px solid rgba(255, 255, 255, 0.02);
}
.mu-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.71rem;
    padding: 2px 4px;
    border-radius: 4px;
    margin-bottom: 3px;
    color: #94a3b8;
}
.mu-active { background: rgba(59, 130, 246, 0.15); color: #f8fafc; }
.mu-val { font-weight: 700; color: #60a5fa; }

/* ── Rules table ── */
.rules-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
    background: rgba(15, 23, 42, 0.45);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    overflow: hidden;
}
.rules-table thead tr {
    background: rgba(255, 255, 255, 0.04);
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.rules-table th {
    padding: 8px 12px;
    font-weight: 600;
    color: #94a3b8;
    font-size: 0.73rem;
    text-align: left;
}
.rules-table td { padding: 7px 12px; border-bottom: 1px solid rgba(255, 255, 255, 0.04); color: #cbd5e1; }

/* ── Divider ── */
.styled-hr {
    border: none;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    margin: 20px 0;
}

/* ── Footer ── */
.footer {
    text-align: center;
    margin-top: 32px;
    padding: 14px;
    font-size: 0.75rem;
    color: #4b5563;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
}
</style>
""", unsafe_allow_html=True)


# ─── Fuzzy Logic Implementation ───────────────────────────────────────────────

def fuzzy_lead_time(x):
    low = max(0.0, (30.0 - x) / 30.0) if x > 0 else 1.0
    if x <= 0:   low = 1.0
    elif x < 30: low = (30.0 - x) / 30.0
    else:        low = 0.0

    if x <= 15 or x >= 120: med = 0.0
    elif x < 60:             med = (x - 15.0) / 45.0
    else:                    med = (120.0 - x) / 60.0

    if x <= 90:   high = 0.0
    elif x < 180: high = (x - 90.0) / 90.0
    else:         high = 1.0

    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}


def fuzzy_adr(x):
    if x <= 0:  low = 1.0
    elif x < 75: low = (75.0 - x) / 75.0
    else:        low = 0.0

    if x <= 50 or x >= 200: med = 0.0
    elif x < 120:            med = (x - 50.0) / 70.0
    else:                    med = (200.0 - x) / 80.0

    if x <= 150:  high = 0.0
    elif x < 250: high = (x - 150.0) / 100.0
    else:         high = 1.0

    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}


def fuzzy_special_requests(x):
    if x <= 0:  low = 1.0
    elif x < 2: low = (2.0 - x) / 2.0
    else:       low = 0.0

    if x <= 1 or x >= 3: med = 0.0
    elif x < 2:           med = x - 1.0
    else:                 med = 3.0 - x

    if x <= 2:  high = 0.0
    elif x < 3: high = x - 2.0
    else:       high = 1.0

    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}


def fuzzy_parking_spaces(x):
    if x <= 0:   low, high = 1.0, 0.0
    elif x < 1:  low, high = 1.0 - x, x
    else:        low, high = 0.0, 1.0
    return {'Rendah': low, 'Tinggi': high}


def fuzzy_previous_cancellations(x):
    if x <= 0:  low = 1.0
    elif x < 1: low = 1.0 - x
    else:       low = 0.0

    if x <= 1:  high = 0.0
    elif x < 2: high = x - 1.0
    else:       high = 1.0

    return {'Rendah': low, 'Tinggi': high}


def mamdani_out_low(z):
    if z <= 0.0:        return 1.0
    elif 0.0 < z < 0.4: return (0.4 - z) / 0.4
    return 0.0

def mamdani_out_med(z):
    if z <= 0.2 or z >= 0.8: return 0.0
    elif z < 0.5:             return (z - 0.2) / 0.3
    return (0.8 - z) / 0.3

def mamdani_out_high(z):
    if z <= 0.6:        return 0.0
    elif 0.6 < z < 1.0: return (z - 0.6) / 0.4
    return 1.0


def evaluate_rules(lt, adr, sr, ps, pc):
    f_lt = fuzzy_lead_time(lt)
    f_adr = fuzzy_adr(adr)
    f_sr = fuzzy_special_requests(sr)
    f_ps = fuzzy_parking_spaces(ps)
    f_pc = fuzzy_previous_cancellations(pc)

    alphas = {
        'R1':  min(f_lt['Tinggi'], f_adr['Tinggi'], f_pc['Tinggi']),
        'R2':  min(f_lt['Rendah'], f_ps['Tinggi']),
        'R3':  min(f_pc['Tinggi'], f_sr['Rendah']),
        'R4':  min(f_lt['Sedang'], f_sr['Tinggi']),
        'R5':  min(f_lt['Tinggi'], f_adr['Rendah'], f_sr['Rendah']),
        'R6':  min(f_lt['Rendah'], f_adr['Sedang'], f_pc['Rendah']),
        'R7':  min(f_lt['Tinggi'], f_sr['Rendah'], f_ps['Rendah']),
        'R8':  min(f_adr['Tinggi'], f_sr['Sedang']),
        'R9':  min(f_pc['Tinggi'], f_ps['Rendah']),
        'R10': min(f_lt['Rendah'], f_adr['Rendah'], f_sr['Tinggi']),
        'R11': min(f_lt['Sedang'], f_adr['Tinggi'], f_pc['Rendah']),
        'R12': min(f_lt['Tinggi'], f_pc['Rendah'], f_sr['Sedang']),
        'R13': min(f_ps['Tinggi'], f_sr['Tinggi']),
        'R14': min(f_lt['Sedang'], f_adr['Sedang'], f_pc['Tinggi']),
        'R15': min(f_lt['Tinggi'], f_adr['Tinggi'], f_sr['Rendah']),
        'R16': min(f_lt['Rendah'], f_pc['Rendah']),
        'R17': min(f_lt['Tinggi'], f_pc['Tinggi']),
        'R18': min(f_adr['Rendah'], f_ps['Tinggi']),
        'R19': min(f_lt['Sedang'], f_pc['Tinggi']),
        'R20': min(f_lt['Sedang'], f_adr['Rendah'], f_sr['Rendah']),
        'R21': min(f_lt['Tinggi'], f_ps['Tinggi']),
        'R22': min(f_adr['Tinggi'], f_pc['Tinggi']),
        'R23': min(f_lt['Rendah'], f_sr['Rendah']),
        'R24': min(f_adr['Sedang'], f_sr['Rendah']),
        'R25': min(f_pc['Rendah'], f_ps['Rendah'], f_sr['Tinggi']),
    }
    consequents_mamdani = {
        'R1': 'Tinggi', 'R2': 'Rendah', 'R3': 'Tinggi',  'R4': 'Rendah',  'R5': 'Sedang',
        'R6': 'Rendah', 'R7': 'Tinggi', 'R8': 'Sedang',  'R9': 'Tinggi',  'R10': 'Rendah',
        'R11': 'Sedang','R12': 'Sedang','R13': 'Rendah', 'R14': 'Tinggi', 'R15': 'Tinggi',
        'R16': 'Rendah', 'R17': 'Tinggi', 'R18': 'Rendah', 'R19': 'Tinggi', 'R20': 'Sedang',
        'R21': 'Rendah', 'R22': 'Tinggi', 'R23': 'Rendah', 'R24': 'Sedang', 'R25': 'Rendah',
    }
    consequents_sugeno = {
        'R1': 0.90, 'R2': 0.10, 'R3': 0.90, 'R4': 0.10, 'R5': 0.50,
        'R6': 0.10, 'R7': 0.90, 'R8': 0.50, 'R9': 0.90, 'R10': 0.10,
        'R11': 0.50,'R12': 0.50,'R13': 0.10,'R14': 0.90, 'R15': 0.90,
        'R16': 0.10, 'R17': 0.90, 'R18': 0.10, 'R19': 0.90, 'R20': 0.50,
        'R21': 0.10, 'R22': 0.90, 'R23': 0.10, 'R24': 0.50, 'R25': 0.10,
    }
    return f_lt, f_adr, f_sr, f_ps, f_pc, alphas, consequents_mamdani, consequents_sugeno


def compute_mamdani(alphas, consequents_mamdani):
    z_vals = np.arange(0.0, 1.01, 0.01)
    num, den = 0.0, 0.0
    for z in z_vals:
        mu_agg = 0.0
        for rule_id, alpha in alphas.items():
            if alpha > 0:
                cons = consequents_mamdani[rule_id]
                mu_val = mamdani_out_low(z) if cons == 'Rendah' else (mamdani_out_med(z) if cons == 'Sedang' else mamdani_out_high(z))
                clipped = min(alpha, mu_val)
                if clipped > mu_agg:
                    mu_agg = clipped
        num += z * mu_agg
        den += mu_agg
    return 0.0 if den == 0.0 else num / den


def compute_sugeno(alphas, consequents_sugeno):
    num, den = 0.0, 0.0
    for rule_id, alpha in alphas.items():
        num += alpha * consequents_sugeno[rule_id]
        den += alpha
    return 0.0 if den == 0.0 else num / den


# ─── Helper: mini fuzzy degree card ───────────────────────────────────────────
def mu_card_html(title, rows):
    rows_html = "".join([
        f'<div class="mu-row{" mu-active" if active else ""}">'
        f'<span style="font-weight:500">{lbl}</span>'
        f'<span class="mu-val">{val:.3f}</span>'
        f'</div>'
        for lbl, val, active in rows
    ])
    return f'<div class="mu-card"><div class="mu-title">{title}</div>{rows_html}</div>'


# ═══════════════════════════════════════════════════════════════
#  LAYOUT
# ═══════════════════════════════════════════════════════════════

# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>Prediksi Pembatalan Reservasi Hotel</h1>
</div>
""", unsafe_allow_html=True)

# ── Input Panel ───────────────────────────────────────────────
st.markdown('<div class="section-label">Input Indicators</div>', unsafe_allow_html=True)
with st.container():
    c1, c2, c3 = st.columns(3)
    with c1:
        lt  = st.slider("Lead Time (Days)", 0, 350, 100, step=1,
                        help="Number of days between booking and arrival date")
        adr = st.slider("Average Daily Rate (EUR)", 0.0, 400.0, 240.0, step=5.0,
                        help="Average cost per night for the booked room")
    with c2:
        sr  = st.slider("Special Requests", 0, 5, 5,
                        help="Number of special requests made by the guest")
        ps  = st.slider("Required Parking Spaces", 0, 4, 2,
                        help="Number of car parking spaces required")
    with c3:
        pc  = st.slider("Previous Cancellations", 0, 10, 10,
                        help="Number of previous bookings cancelled by this customer")

# ── Compute ───────────────────────────────────────────────────
f_lt, f_adr, f_sr, f_ps, f_pc, alphas, consequents_mamdani, consequents_sugeno = evaluate_rules(lt, adr, sr, ps, pc)
prob_mamdani = compute_mamdani(alphas, consequents_mamdani)
prob_sugeno  = compute_sugeno(alphas, consequents_sugeno)

# ── Result Cards ──────────────────────────────────────────────
st.markdown('<div class="section-label" style="margin-top:4px">Prediction Results</div>', unsafe_allow_html=True)
r1, r2 = st.columns(2)

def result_card_html(engine_label, prob, fill_class):
    badge_class = "badge-safe" if prob < 0.5 else "badge-danger"
    badge_text  = "Low Cancellation Risk" if prob < 0.5 else "High Cancellation Risk"
    circ_color  = "#3b82f6" if fill_class == "prog-fill-blue" else "#8b5cf6"
    offset      = 263.89 * (1 - prob)
    return (
        f'<div class="result-card">'
        f'<svg width="88" height="88" viewBox="0 0 100 100" style="flex-shrink:0">'
        f'<circle cx="50" cy="50" r="42" stroke="rgba(255,255,255,0.06)" stroke-width="8" fill="transparent"/>'
        f'<circle cx="50" cy="50" r="42" stroke="{circ_color}" stroke-width="8" fill="transparent" '
        f'stroke-dasharray="263.89" stroke-dashoffset="{offset:.2f}" '
        f'stroke-linecap="round" transform="rotate(-90 50 50)"/>'
        f'<text x="50" y="54" text-anchor="middle" font-size="16" font-weight="800" '
        f'fill="{circ_color}" font-family="Inter,sans-serif">{prob*100:.0f}%</text>'
        f'</svg>'
        f'<div style="flex-grow:1">'
        f'<div class="result-label">{engine_label}</div>'
        f'<div class="result-value">{prob*100:.2f}%</div>'
        f'<span class="badge {badge_class}">{badge_text}</span>'
        f'<div class="prog-wrap">'
        f'<span class="prog-label">0%</span>'
        f'<div class="prog-track">'
        f'<div class="{fill_class}" style="width:{prob*100:.2f}%"></div>'
        f'</div>'
        f'<span class="prog-label">100%</span>'
        f'</div>'
        f'</div>'
        f'</div>'
    )

with r1:
    st.markdown(result_card_html("MAMDANI ENGINE PROBABILITY", prob_mamdani, "prog-fill-blue"),
                unsafe_allow_html=True)
with r2:
    st.markdown(result_card_html("SUGENO ENGINE PROBABILITY", prob_sugeno, "prog-fill-purple"),
                unsafe_allow_html=True)

# ── Divider ───────────────────────────────────────────────────
st.markdown('<div class="styled-hr"></div>', unsafe_allow_html=True)

# ── Analysis Tabs ─────────────────────────────────────────────
st.markdown('<div class="section-label">Analysis &amp; Defuzzification</div>', unsafe_allow_html=True)

tab_plots, tab_degrees, tab_details, tab_rules = st.tabs([
    "Membership Function Plots",
    "Fuzzified Degrees (μ)",
    "Fuzzy Engine Calculations",
    "Fired Rules & Strengths",
])

# ── Tab 1: Plots ──────────────────────────────────────────────
with tab_plots:
    st.markdown('<div class="section-label">Derajat Keanggotaan untuk Setiap Input</div>', unsafe_allow_html=True)

    PLOT_BG   = "#0f172a"
    GRID_CLR  = "#1e293b"
    CLR_LOW   = "#10b981"   # green  – Rendah
    CLR_MED   = "#f59e0b"   # amber  – Sedang
    CLR_HIGH  = "#ef4444"   # red    – Tinggi
    CLR_VLINE = "#a78bfa"

    def style_ax(ax, title):
        ax.set_facecolor(PLOT_BG)
        ax.set_title(title, fontsize=9, fontweight='bold', color='#f8fafc', pad=8)
        ax.set_ylabel('Derajat Keanggotaan', fontsize=7.5, color='#94a3b8')
        ax.tick_params(labelsize=7, colors='#94a3b8')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#1e293b')
        ax.spines['bottom'].set_color('#1e293b')
        ax.grid(True, linestyle='--', alpha=0.5, color=GRID_CLR)
        ax.set_ylim(-0.05, 1.12)
        legend = ax.legend(fontsize=7, framealpha=0.9, facecolor='#0b0f19', edgecolor='#1e293b', loc='upper right')
        if legend:
            for text in legend.get_texts():
                text.set_color('#f8fafc')

    col_t1, col_t2, col_t3 = st.columns(3)
    col_b1, col_b2 = st.columns(2)

    # Lead Time
    fig_lt, ax_lt = plt.subplots(figsize=(4.2, 2.6))
    fig_lt.patch.set_facecolor(PLOT_BG)
    x_lt = np.linspace(0, 350, 500)
    ax_lt.plot(x_lt, [fuzzy_lead_time(v)['Rendah'] for v in x_lt], color=CLR_LOW,  lw=1.8, label='Rendah')
    ax_lt.plot(x_lt, [fuzzy_lead_time(v)['Sedang'] for v in x_lt], color=CLR_MED,  lw=1.8, label='Sedang')
    ax_lt.plot(x_lt, [fuzzy_lead_time(v)['Tinggi'] for v in x_lt], color=CLR_HIGH, lw=1.8, label='Tinggi')
    ax_lt.axvline(lt, color=CLR_VLINE, linestyle='--', lw=1.4, alpha=0.9)
    ax_lt.scatter([lt], [fuzzy_lead_time(lt)['Rendah']], color=CLR_VLINE, s=28, zorder=5)
    style_ax(ax_lt, 'Lead Time (Days)')
    with col_t1: st.pyplot(fig_lt); plt.close(fig_lt)

    # ADR
    fig_adr, ax_adr = plt.subplots(figsize=(4.2, 2.6))
    fig_adr.patch.set_facecolor(PLOT_BG)
    x_adr = np.linspace(0, 400, 500)
    ax_adr.plot(x_adr, [fuzzy_adr(v)['Rendah'] for v in x_adr], color=CLR_LOW,  lw=1.8, label='Rendah')
    ax_adr.plot(x_adr, [fuzzy_adr(v)['Sedang'] for v in x_adr], color=CLR_MED,  lw=1.8, label='Sedang')
    ax_adr.plot(x_adr, [fuzzy_adr(v)['Tinggi'] for v in x_adr], color=CLR_HIGH, lw=1.8, label='Tinggi')
    ax_adr.axvline(adr, color=CLR_VLINE, linestyle='--', lw=1.4, alpha=0.9)
    ax_adr.scatter([adr], [fuzzy_adr(adr)['Sedang']], color=CLR_VLINE, s=28, zorder=5)
    style_ax(ax_adr, 'Average Daily Rate (EUR)')
    with col_t2: st.pyplot(fig_adr); plt.close(fig_adr)

    # Special Requests
    fig_sr, ax_sr = plt.subplots(figsize=(4.2, 2.6))
    fig_sr.patch.set_facecolor(PLOT_BG)
    x_sr = np.linspace(0, 5, 500)
    ax_sr.plot(x_sr, [fuzzy_special_requests(v)['Rendah'] for v in x_sr], color=CLR_LOW,  lw=1.8, label='Rendah')
    ax_sr.plot(x_sr, [fuzzy_special_requests(v)['Sedang'] for v in x_sr], color=CLR_MED,  lw=1.8, label='Sedang')
    ax_sr.plot(x_sr, [fuzzy_special_requests(v)['Tinggi'] for v in x_sr], color=CLR_HIGH, lw=1.8, label='Tinggi')
    ax_sr.axvline(sr, color=CLR_VLINE, linestyle='--', lw=1.4, alpha=0.9)
    ax_sr.scatter([sr], [fuzzy_special_requests(sr)['Tinggi']], color=CLR_VLINE, s=28, zorder=5)
    style_ax(ax_sr, 'Special Requests')
    with col_t3: st.pyplot(fig_sr); plt.close(fig_sr)

    # Parking Spaces
    fig_ps, ax_ps = plt.subplots(figsize=(4.2, 2.6))
    fig_ps.patch.set_facecolor(PLOT_BG)
    x_ps = np.linspace(0, 4, 500)
    ax_ps.plot(x_ps, [fuzzy_parking_spaces(v)['Rendah'] for v in x_ps], color=CLR_LOW,  lw=1.8, label='Rendah')
    ax_ps.plot(x_ps, [fuzzy_parking_spaces(v)['Tinggi'] for v in x_ps], color=CLR_HIGH, lw=1.8, label='Tinggi')
    ax_ps.axvline(ps, color=CLR_VLINE, linestyle='--', lw=1.4, alpha=0.9)
    style_ax(ax_ps, 'Required Parking Spaces')
    with col_b1: st.pyplot(fig_ps); plt.close(fig_ps)

    # Previous Cancellations
    fig_pc, ax_pc = plt.subplots(figsize=(4.2, 2.6))
    fig_pc.patch.set_facecolor(PLOT_BG)
    x_pc = np.linspace(0, 10, 500)
    ax_pc.plot(x_pc, [fuzzy_previous_cancellations(v)['Rendah'] for v in x_pc], color=CLR_LOW,  lw=1.8, label='Rendah')
    ax_pc.plot(x_pc, [fuzzy_previous_cancellations(v)['Tinggi'] for v in x_pc], color=CLR_HIGH, lw=1.8, label='Tinggi')
    ax_pc.axvline(pc, color=CLR_VLINE, linestyle='--', lw=1.4, alpha=0.9)
    style_ax(ax_pc, 'Previous Cancellations')
    with col_b2: st.pyplot(fig_pc); plt.close(fig_pc)


# ── Tab 2: Degrees ────────────────────────────────────────────
with tab_degrees:
    st.markdown('<div class="section-label">Membership Degree (μ) for Each Input Variable</div>',
                unsafe_allow_html=True)
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    with mc1:
        st.markdown(mu_card_html(f"Lead Time ({lt})", [
            ("Rendah", f_lt['Rendah'], f_lt['Rendah'] > 0),
            ("Sedang", f_lt['Sedang'], f_lt['Sedang'] > 0),
            ("Tinggi", f_lt['Tinggi'], f_lt['Tinggi'] > 0),
        ]), unsafe_allow_html=True)
    with mc2:
        st.markdown(mu_card_html(f"ADR ({adr:.0f})", [
            ("Rendah", f_adr['Rendah'], f_adr['Rendah'] > 0),
            ("Sedang", f_adr['Sedang'], f_adr['Sedang'] > 0),
            ("Tinggi", f_adr['Tinggi'], f_adr['Tinggi'] > 0),
        ]), unsafe_allow_html=True)
    with mc3:
        st.markdown(mu_card_html(f"Special Req. ({sr})", [
            ("Rendah", f_sr['Rendah'], f_sr['Rendah'] > 0),
            ("Sedang", f_sr['Sedang'], f_sr['Sedang'] > 0),
            ("Tinggi", f_sr['Tinggi'], f_sr['Tinggi'] > 0),
        ]), unsafe_allow_html=True)
    with mc4:
        st.markdown(mu_card_html(f"Parking ({ps})", [
            ("Rendah", f_ps['Rendah'], f_ps['Rendah'] > 0),
            ("Tinggi", f_ps['Tinggi'], f_ps['Tinggi'] > 0),
        ]), unsafe_allow_html=True)
    with mc5:
        st.markdown(mu_card_html(f"Prev. Cancel ({pc})", [
            ("Rendah", f_pc['Rendah'], f_pc['Rendah'] > 0),
            ("Tinggi", f_pc['Tinggi'], f_pc['Tinggi'] > 0),
        ]), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    data_deg = {
        "Variable": ["Lead Time"]*3 + ["ADR"]*3 + ["Special Requests"]*3 + ["Parking"]*2 + ["Prev. Cancels"]*2,
        "Linguistic Set": [
            "Rendah","Sedang","Tinggi",
            "Rendah","Sedang","Tinggi",
            "Rendah","Sedang","Tinggi",
            "Rendah","Tinggi",
            "Rendah","Tinggi",
        ],
        "μ (Degree)": [
            f_lt['Rendah'], f_lt['Sedang'], f_lt['Tinggi'],
            f_adr['Rendah'], f_adr['Sedang'], f_adr['Tinggi'],
            f_sr['Rendah'], f_sr['Sedang'], f_sr['Tinggi'],
            f_ps['Rendah'], f_ps['Tinggi'],
            f_pc['Rendah'], f_pc['Tinggi'],
        ]
    }
    df_deg = pd.DataFrame(data_deg)
    st.dataframe(df_deg.style.format({"μ (Degree)": "{:.4f}"}), use_container_width=True, hide_index=True)


# ── Tab 3: Calculations ───────────────────────────────────────
with tab_details:
    st.markdown("""
    ### Fuzzy Logic — Step-by-Step Calculations

    **1 · Fuzzification**
    Each crisp numeric input is converted into membership values $\\mu \\in [0, 1]$ using
    piecewise-linear membership functions (triangular / trapezoidal).

    **2 · Rule Evaluation (25 rules)**
    - **AND operator**: $\\min(\\mu_{A}, \\mu_{B}, \\dots)$ → firing strength $\\alpha_i$
    - **Mamdani implication**: clips the consequent MF at $\\alpha_i$ (max–min composition)
    - **Sugeno implication**: weights the constant consequent $k_i$ by $\\alpha_i$

    **3 · Defuzzification**
    | Method | Formula |
    |--------|---------|
    | Mamdani (Centroid) | $z^* = \\dfrac{\\sum z \\cdot \\mu_{agg}(z)}{\\sum \\mu_{agg}(z)}$, $\\Delta z = 0.01$ |
    | Sugeno (Weighted Avg) | $z^* = \\dfrac{\\sum \\alpha_i \\cdot k_i}{\\sum \\alpha_i}$ |

    > **Threshold**: $z^* \\geq 0.5$ → High Cancellation Risk; $z^* < 0.5$ → Low Risk.
    """)


# ── Tab 4: Fired Rules ────────────────────────────────────────
with tab_rules:
    st.markdown('<div class="section-label">Fired Rules & Consequent Mapping (sorted by strength)</div>',
                unsafe_allow_html=True)
    all_rules = sorted(
        [{"Rule": r_id,
          "Firing Strength (α)": strg,
          "Mamdani Output": consequents_mamdani[r_id],
          "Sugeno Constant (k)": consequents_sugeno[r_id]}
         for r_id, strg in alphas.items()],
        key=lambda x: x["Firing Strength (α)"], reverse=True
    )
    df_rules = pd.DataFrame(all_rules)
    st.dataframe(
        df_rules.style.format({"Firing Strength (α)": "{:.4f}", "Sugeno Constant (k)": "{:.2f}"}),
        use_container_width=True, hide_index=True
    )

    with st.expander("Daftar Lengkap Deskripsi 25 Aturan Fuzzy (Linguistic Rules)", expanded=False):
        st.markdown("""
        * **R1**: IF Lead Time **Tinggi** AND ADR **Tinggi** AND Previous Cancellations **Tinggi** &rarr; Risiko **Tinggi**
        * **R2**: IF Lead Time **Rendah** AND Required Parking **Tinggi** &rarr; Risiko **Rendah**
        * **R3**: IF Previous Cancellations **Tinggi** AND Special Requests **Rendah** &rarr; Risiko **Tinggi**
        * **R4**: IF Lead Time **Sedang** AND Special Requests **Tinggi** &rarr; Risiko **Rendah**
        * **R5**: IF Lead Time **Tinggi** AND ADR **Rendah** AND Special Requests **Rendah** &rarr; Risiko **Sedang**
        * **R6**: IF Lead Time **Rendah** AND ADR **Sedang** AND Previous Cancellations **Rendah** &rarr; Risiko **Rendah**
        * **R7**: IF Lead Time **Tinggi** AND Special Requests **Rendah** AND Required Parking **Rendah** &rarr; Risiko **Tinggi**
        * **R8**: IF ADR **Tinggi** AND Special Requests **Sedang** &rarr; Risiko **Sedang**
        * **R9**: IF Previous Cancellations **Tinggi** AND Required Parking **Rendah** &rarr; Risiko **Tinggi**
        * **R10**: IF Lead Time **Rendah** AND ADR **Rendah** AND Special Requests **Tinggi** &rarr; Risiko **Rendah**
        * **R11**: IF Lead Time **Sedang** AND ADR **Tinggi** AND Previous Cancellations **Rendah** &rarr; Risiko **Sedang**
        * **R12**: IF Lead Time **Tinggi** AND Previous Cancellations **Rendah** AND Special Requests **Sedang** &rarr; Risiko **Sedang**
        * **R13**: IF Required Parking **Tinggi** AND Special Requests **Tinggi** &rarr; Risiko **Rendah**
        * **R14**: IF Lead Time **Sedang** AND ADR **Sedang** AND Previous Cancellations **Tinggi** &rarr; Risiko **Tinggi**
        * **R15**: IF Lead Time **Tinggi** AND ADR **Tinggi** AND Special Requests **Rendah** &rarr; Risiko **Tinggi**
        * **R16**: IF Lead Time **Rendah** AND Previous Cancellations **Rendah** &rarr; Risiko **Rendah**
        * **R17**: IF Lead Time **Tinggi** AND Previous Cancellations **Tinggi** &rarr; Risiko **Tinggi**
        * **R18**: IF ADR **Rendah** AND Required Parking **Tinggi** &rarr; Risiko **Rendah**
        * **R19**: IF Lead Time **Sedang** AND Previous Cancellations **Tinggi** &rarr; Risiko **Tinggi**
        * **R20**: IF Lead Time **Sedang** AND ADR **Rendah** AND Special Requests **Rendah** &rarr; Risiko **Sedang**
        * **R21**: IF Lead Time **Tinggi** AND Required Parking **Tinggi** &rarr; Risiko **Rendah**
        * **R22**: IF ADR **Tinggi** AND Previous Cancellations **Tinggi** &rarr; Risiko **Tinggi**
        * **R23**: IF Lead Time **Rendah** AND Special Requests **Rendah** &rarr; Risiko **Rendah**
        * **R24**: IF ADR **Sedang** AND Special Requests **Rendah** &rarr; Risiko **Sedang**
        * **R25**: IF Previous Cancellations **Rendah** AND Required Parking **Rendah** AND Special Requests **Tinggi** &rarr; Risiko **Rendah**
        """)


# ─── Bottom Summary: Fuzzy Degrees + Top Rules ────────────────────────────────
st.markdown('<div class="styled-hr"></div>', unsafe_allow_html=True)
bot1, bot2 = st.columns([1, 1.5])

with bot1:
    st.markdown('<div class="section-label">Fuzzified Degrees Summary</div>', unsafe_allow_html=True)
    summary_data = {
        "Feature": [
            f"Lead Time ({lt})", "", "",
            f"ADR ({adr:.0f})", "", "",
            f"Special Req. ({sr})", "", "",
            f"Parking ({ps})", "",
            f"Prev. Cancel ({pc})", "",
        ],
        "Set": [
            "Rendah","Sedang","Tinggi",
            "Rendah","Sedang","Tinggi",
            "Rendah","Sedang","Tinggi",
            "Rendah","Tinggi",
            "Rendah","Tinggi",
        ],
        "μ": [
            f_lt['Rendah'], f_lt['Sedang'], f_lt['Tinggi'],
            f_adr['Rendah'], f_adr['Sedang'], f_adr['Tinggi'],
            f_sr['Rendah'], f_sr['Sedang'], f_sr['Tinggi'],
            f_ps['Rendah'], f_ps['Tinggi'],
            f_pc['Rendah'], f_pc['Tinggi'],
        ]
    }
    df_summary = pd.DataFrame(summary_data)
    st.dataframe(df_summary.style.format({"μ": "{:.4f}"}), use_container_width=True, hide_index=True)

with bot2:
    st.markdown('<div class="section-label">Top 5 Fired Rules</div>', unsafe_allow_html=True)
    active_top5 = sorted(
        [{"id": r_id, "strength": strg, "mamdani": consequents_mamdani[r_id], "sugeno": consequents_sugeno[r_id]}
         for r_id, strg in alphas.items() if strg > 0],
        key=lambda x: x["strength"], reverse=True
    )[:5]

    if active_top5:
        COLOR_MAP = {'Rendah': '#10b981', 'Sedang': '#f59e0b', 'Tinggi': '#ef4444'}
        ICON_MAP  = {'Rendah': 'Safe', 'Sedang': 'Warning', 'Tinggi': 'Alert'}
        rows_html = ""
        for r in active_top5:
            dot = COLOR_MAP.get(r['mamdani'], '#6b7280')
            text_desc = ICON_MAP.get(r['mamdani'], 'None')
            bar_w = r['strength'] * 100
            rows_html += (
                f'<tr>'
                f'<td style="font-weight:700;color:#f8fafc">{r["id"]}</td>'
                f'<td><span style="color:{dot}; font-weight: bold;">{text_desc}</span></td>'
                f'<td style="color:#cbd5e1">Constant ({r["sugeno"]:.2f})</td>'
                f'<td>'
                f'<div style="background:rgba(255,255,255,0.06);border-radius:999px;height:5px;width:90px;overflow:hidden">'
                f'<div style="background:linear-gradient(90deg, #3b82f6, #60a5fa);width:{bar_w:.1f}%;height:100%;border-radius:999px"></div>'
                f'</div>'
                f'</td>'
                f'<td style="font-weight:700;color:#f8fafc;text-align:right">{r["strength"]:.4f}</td>'
                f'</tr>'
            )
        st.markdown(
            f'<table class="rules-table">'
            f'<thead><tr><th>Rule</th><th>Mamdani</th><th>Sugeno</th><th>Strength</th><th style="text-align:right">α</th></tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            f'</table>',
            unsafe_allow_html=True
        )
    else:
        st.info("No active rules for the current input values.")


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with Streamlit &nbsp;·&nbsp; Fuzzy Logic (Mamdani &amp; Sugeno) from Scratch
    &nbsp;·&nbsp; Hotel Booking Cancellation Predictor
</div>
""", unsafe_allow_html=True)
