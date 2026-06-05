import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Premium CSS Styling
dark_mode = st.session_state.get('dark_mode', False)
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False
if st.button('Toggle Dark/Light Mode'):
    st.session_state.dark_mode = not st.session_state.dark_mode

if st.session_state.dark_mode:
    primary_bg = "#1e1e1e"
    card_bg = "#2b2b2b"
    text_color = "#ffffff"
    gradient = "linear-gradient(135deg, #4A90E2, #9013FE)"
else:
    primary_bg = "#F5F7FA"
    card_bg = "white"
    text_color = "#000000"
    gradient = "linear-gradient(135deg, #007AFF, #4DA3FF)"

custom_css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*='css']{{
    font-family:'Inter',sans-serif;
    background:{primary_bg};
    color:{text_color};
}}
.main{{
    background:{primary_bg};
}}
/* Header */
.apple-header{{
    background:{gradient};
    padding:35px;
    border-radius:24px;
    text-align:center;
    color:white;
    margin-bottom:25px;
    box-shadow:0 10px 25px rgba(0,122,255,.2);
}}
/* Section */
.section-title{{
    font-size:1.35rem;
    font-weight:700;
    color:{text_color};
    margin-bottom:15px;
}}
/* Cards */
.apple-card{{
    background:{card_bg};
    border-radius:24px;
    padding:24px;
    box-shadow:0 4px 20px rgba(0,0,0,.05);
    border:none;
}}
/* Metric */
.metric-value{{
    font-size:3rem;
    font-weight:700;
    color:{text_color};
    text-align:center;
}}
.metric-label{{
    font-size:1rem;
    color:{text_color};
    text-align:center;
}}
/* Status */
.status-good{{
    background:#E8FFF0;
    color:#16A34A;
    padding:10px 18px;
    border-radius:999px;
    text-align:center;
    font-weight:600;
}}
.status-danger{{
    background:#FFF1F2;
    color:#DC2626;
    padding:10px 18px;
    border-radius:999px;
    text-align:center;
    font-weight:600;
}}
/* Tabs */
.stTabs [data-baseweb="tab"]{{
    border-radius:12px;
    background:#F2F2F7;
    margin-right:5px;
}}
.stTabs [aria-selected="true"]{{
    background:#007AFF;
    color:white;
}}
/* Hide Streamlit default UI */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ----------------- FUZZY LOGIC IMPLEMENTATION (FROM SCRATCH) -----------------

def fuzzy_lead_time(x):
    if x <= 0: low = 1.0
    elif 0 < x < 30: low = (30.0 - x) / 30.0
    else: low = 0.0
        
    if x <= 15 or x >= 120: med = 0.0
    elif 15 < x < 60: med = (x - 15.0) / 45.0
    else: med = (120.0 - x) / 60.0
        
    if x <= 90: high = 0.0
    elif 90 < x < 180: high = (x - 90.0) / 90.0
    else: high = 1.0
        
    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}

def fuzzy_adr(x):
    if x <= 0: low = 1.0
    elif 0 < x < 75: low = (75.0 - x) / 75.0
    else: low = 0.0
        
    if x <= 50 or x >= 200: med = 0.0
    elif 50 < x < 120: med = (x - 50.0) / 70.0
    else: med = (200.0 - x) / 80.0
        
    if x <= 150: high = 0.0
    elif 150 < x < 250: high = (x - 150.0) / 100.0
    else: high = 1.0
        
    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}

def fuzzy_special_requests(x):
    if x <= 0: low = 1.0
    elif 0 < x < 2: low = (2.0 - x) / 2.0
    else: low = 0.0
        
    if x <= 1 or x >= 3: med = 0.0
    elif 1 < x < 2: med = x - 1.0
    else: med = 3.0 - x
        
    if x <= 2: high = 0.0
    elif 2 < x < 3: high = x - 2.0
    else: high = 1.0
        
    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}

def fuzzy_parking_spaces(x):
    if x <= 0:
        low = 1.0
        high = 0.0
    elif 0 < x < 1:
        low = 1.0 - x
        high = x
    else:
        low = 0.0
        high = 1.0
    return {'Rendah': low, 'Tinggi': high}

def fuzzy_previous_cancellations(x):
    if x <= 0: low = 1.0
    elif 0 < x < 1: low = 1.0 - x
    else: low = 0.0
        
    if x <= 1: high = 0.0
    elif 1 < x < 2: high = x - 1.0
    else: high = 1.0
        
    return {'Rendah': low, 'Tinggi': high}

# Mamdani Output MFs
def mamdani_out_low(z):
    if z <= 0.0: return 1.0
    elif 0.0 < z < 0.4: return (0.4 - z) / 0.4
    else: return 0.0

def mamdani_out_med(z):
    if z <= 0.2 or z >= 0.8: return 0.0
    elif 0.2 < z < 0.5: return (z - 0.2) / 0.3
    else: return (0.8 - z) / 0.3

def mamdani_out_high(z):
    if z <= 0.6: return 0.0
    elif 0.6 < z < 1.0: return (z - 0.6) / 0.4
    else: return 1.0

def evaluate_rules(lt, adr, sr, ps, pc):
    f_lt = fuzzy_lead_time(lt)
    f_adr = fuzzy_adr(adr)
    f_sr = fuzzy_special_requests(sr)
    f_ps = fuzzy_parking_spaces(ps)
    f_pc = fuzzy_previous_cancellations(pc)
    
    alphas = {}
    
    # Rules
    alphas['R1'] = min(f_lt['Tinggi'], f_adr['Tinggi'], f_pc['Tinggi'])
    alphas['R2'] = min(f_lt['Rendah'], f_ps['Tinggi'])
    alphas['R3'] = min(f_pc['Tinggi'], f_sr['Rendah'])
    alphas['R4'] = min(f_lt['Sedang'], f_sr['Tinggi'])
    alphas['R5'] = min(f_lt['Tinggi'], f_adr['Rendah'], f_sr['Rendah'])
    alphas['R6'] = min(f_lt['Rendah'], f_adr['Sedang'], f_pc['Rendah'])
    alphas['R7'] = min(f_lt['Tinggi'], f_sr['Rendah'], f_ps['Rendah'])
    alphas['R8'] = min(f_adr['Tinggi'], f_sr['Sedang'])
    alphas['R9'] = min(f_pc['Tinggi'], f_ps['Rendah'])
    alphas['R10'] = min(f_lt['Rendah'], f_adr['Rendah'], f_sr['Tinggi'])
    alphas['R11'] = min(f_lt['Sedang'], f_adr['Tinggi'], f_pc['Rendah'])
    alphas['R12'] = min(f_lt['Tinggi'], f_pc['Rendah'], f_sr['Sedang'])
    alphas['R13'] = min(f_ps['Tinggi'], f_sr['Tinggi'])
    alphas['R14'] = min(f_lt['Sedang'], f_adr['Sedang'], f_pc['Tinggi'])
    alphas['R15'] = min(f_lt['Tinggi'], f_adr['Tinggi'], f_sr['Rendah'])
    
    consequents_mamdani = {
        'R1': 'Tinggi', 'R2': 'Rendah', 'R3': 'Tinggi', 'R4': 'Rendah', 'R5': 'Sedang',
        'R6': 'Rendah', 'R7': 'Tinggi', 'R8': 'Sedang', 'R9': 'Tinggi', 'R10': 'Rendah',
        'R11': 'Sedang', 'R12': 'Sedang', 'R13': 'Rendah', 'R14': 'Tinggi', 'R15': 'Tinggi'
    }
    
    consequents_sugeno = {
        'R1': 0.90, 'R2': 0.10, 'R3': 0.90, 'R4': 0.10, 'R5': 0.50,
        'R6': 0.10, 'R7': 0.90, 'R8': 0.50, 'R9': 0.90, 'R10': 0.10,
        'R11': 0.50, 'R12': 0.50, 'R13': 0.10, 'R14': 0.90, 'R15': 0.90
    }
    
    return f_lt, f_adr, f_sr, f_ps, f_pc, alphas, consequents_mamdani, consequents_sugeno

def compute_mamdani(alphas, consequents_mamdani):
    z_vals = np.arange(0.0, 1.01, 0.01)
    numerator = 0.0
    denominator = 0.0
    
    for z in z_vals:
        mu_agg = 0.0
        for rule_id, alpha in alphas.items():
            if alpha > 0:
                cons = consequents_mamdani[rule_id]
                if cons == 'Rendah':
                    mu_val = mamdani_out_low(z)
                elif cons == 'Sedang':
                    mu_val = mamdani_out_med(z)
                else:
                    mu_val = mamdani_out_high(z)
                
                clipped_val = min(alpha, mu_val)
                if clipped_val > mu_agg:
                    mu_agg = clipped_val
        
        numerator += z * mu_agg
        denominator += mu_agg
        
    if denominator == 0.0: return 0.0
    return numerator / denominator

def compute_sugeno(alphas, consequents_sugeno):
    numerator = 0.0
    denominator = 0.0
    for rule_id, alpha in alphas.items():
        k_val = consequents_sugeno[rule_id]
        numerator += alpha * k_val
        denominator += alpha
    if denominator == 0.0: return 0.0
    return numerator / denominator

# ----------------- WEB LAYOUT -----------------

# Header Card
st.markdown("""
<div class="apple-header">
    <h1>🏨 Hotel Booking Cancellation Predictor</h1>
    <p>Interactive Fuzzy Logic Inference System (Mamdani vs Sugeno) Built Completely From Scratch</p>
</div>
""", unsafe_allow_html=True)
# Custom CSS for larger tabs and refined UI
st.markdown("""
<style>
/* Expand tab container */
section[data-testid="stTabs"] {margin-top: 20px;}
/* Increase tab content height */
div[data-testid="stTabContent"] {min-height: 500px;}
/* Replace badge emojis with icons */
.badge-low {color: #16a34a; font-weight: bold;}
.badge-high {color: #dc2626; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

col_input1, col_input2 = st.columns(2)
with col_input1:
    lt = st.slider("📅 Lead Time (Days)", 0, 350, 100, step=1, help="Number of days between booking and arrival")
    adr = st.slider("🏷️ Average Daily Rate (EUR)", 0.0, 400.0, 240.0, step=5.0, help="Average cost per night for the room")
with col_input2:
    sr = st.slider("⭐ Special Requests", 0, 5, 5, help="Number of special requests made by the guest")
    ps = st.slider("🅿️ Required Parking Spaces", 0, 4, 2, help="Number of car parking spaces requested")
    pc = st.slider("🔄 Previous Cancellations", 0, 10, 10, help="Number of previous bookings canceled by this customer")

# Calculations
f_lt, f_adr, f_sr, f_ps, f_pc, alphas, consequents_mamdani, consequents_sugeno = evaluate_rules(lt, adr, sr, ps, pc)
prob_mamdani = compute_mamdani(alphas, consequents_mamdani)
prob_sugeno = compute_sugeno(alphas, consequents_sugeno)

col_metric1, col_metric2 = st.columns(2)

with col_metric1:
    # Mamdani Card
    risk_mamdani = "Low Cancellation Risk" if prob_mamdani < 0.5 else "High Cancellation Risk"
    status_class = "status-good" if prob_mamdani < 0.5 else "status-danger"
    badge_icon = "<span class='badge-low'>✅</span>" if prob_mamdani < 0.5 else "<span class='badge-high'>❗</span>"
    
    st.markdown(f"""
    <div class="apple-card" style="display: flex; align-items: center; justify-content: space-between;">
        <!-- Circular Progress Ring on Left -->
        <div style="flex-shrink: 0; margin-right: 20px;">
            <svg width="90" height="90" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="42" stroke="#e2e8f0" stroke-width="8" fill="transparent"/>
                <circle cx="50" cy="50" r="42" stroke="#007AFF" stroke-width="8" fill="transparent"
                        stroke-dasharray="263.89" stroke-dashoffset="{263.89 * (1 - prob_mamdani)}"
                        stroke-linecap="round"/>
                <!-- Shield Icon in Center -->
                <path d="M50 25 L70 33 V53 C70 65 50 73 50 73 C50 73 30 65 30 53 V33 Z" fill="none" stroke="#007AFF" stroke-width="3"/>
                <path d="M43 49 L48 54 L57 43" fill="none" stroke="#007AFF" stroke-width="3"/>
            </svg>
        </div>
        <!-- Info on Right -->
        <div style="flex-grow: 1; text-align: left;">
            <div class="metric-label" style="text-align: left;">MAMDANI ENGINE PROBABILITY</div>
            <div class="metric-value" style="text-align: left; color: #1c1c1e; font-size: 2.2rem; margin: 4px 0;">{prob_mamdani*100:.2f}%</div>
            <div class="{status_class}" style="font-size: 0.85rem; padding: 4px 12px; margin-top: 5px;">{badge_icon} {risk_mamdani}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    # Horizontal progress bar
    st.markdown(f"""
    <div style="display: flex; align-items: center; margin-top: -10px; margin-bottom: 20px; padding: 0 10px;">
        <span style="font-size: 0.75rem; color: #8e8e93;">0%</span>
        <div style="background-color: #f2f2f7; border-radius: 9999px; height: 6px; flex-grow: 1; margin: 0 10px; overflow: hidden;">
            <div style="background-color: #007AFF; width: {prob_mamdani*100}%; height: 100%; border-radius: 9999px;"></div>
        </div>
        <span style="font-size: 0.75rem; color: #8e8e93;">100%</span>
    </div>
    """, unsafe_allow_html=True)

with col_metric2:
    # Sugeno Card
    risk_sugeno = "Low Cancellation Risk" if prob_sugeno < 0.5 else "High Cancellation Risk"
    status_class = "status-good" if prob_sugeno < 0.5 else "status-danger"
    badge_icon = "<span class='badge-low'>✅</span>" if prob_sugeno < 0.5 else "<span class='badge-high'>❗</span>"
    
    st.markdown(f"""
    <div class="apple-card" style="display: flex; align-items: center; justify-content: space-between;">
        <!-- Circular Progress Ring on Left -->
        <div style="flex-shrink: 0; margin-right: 20px;">
            <svg width="90" height="90" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="42" stroke="#e2e8f0" stroke-width="8" fill="transparent"/>
                <circle cx="50" cy="50" r="42" stroke="#007AFF" stroke-width="8" fill="transparent"
                        stroke-dasharray="263.89" stroke-dashoffset="{263.89 * (1 - prob_sugeno)}"
                        stroke-linecap="round"/>
                <!-- Shield Icon in Center -->
                <path d="M50 25 L70 33 V53 C70 65 50 73 50 73 C50 73 30 65 30 53 V33 Z" fill="none" stroke="#007AFF" stroke-width="3"/>
                <path d="M43 49 L48 54 L57 43" fill="none" stroke="#007AFF" stroke-width="3"/>
            </svg>
        </div>
        <!-- Info on Right -->
        <div style="flex-grow: 1; text-align: left;">
            <div class="metric-label" style="text-align: left;">SUGENO ENGINE PROBABILITY</div>
            <div class="metric-value" style="text-align: left; color: #1c1c1e; font-size: 2.2rem; margin: 4px 0;">{prob_sugeno*100:.2f}%</div>
            <div class="{status_class}" style="font-size: 0.85rem; padding: 4px 12px; margin-top: 5px;">{badge_icon} {risk_sugeno}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    # Horizontal progress bar
    st.markdown(f"""
    <div style="display: flex; align-items: center; margin-top: -10px; margin-bottom: 20px; padding: 0 10px;">
        <span style="font-size: 0.75rem; color: #8e8e93;">0%</span>
        <div style="background-color: #f2f2f7; border-radius: 9999px; height: 6px; flex-grow: 1; margin: 0 10px; overflow: hidden;">
            <div style="background-color: #007AFF; width: {prob_sugeno*100}%; height: 100%; border-radius: 9999px;"></div>
        </div>
        <span style="font-size: 0.75rem; color: #8e8e93;">100%</span>
    </div>
    """, unsafe_allow_html=True)

    # 3. Tabbed Details for Visualizations
    tab_plots, tab_degrees, tab_details, tab_rules = st.tabs([
        "📊 Membership Function Plots", 
        "⚙️ Fuzzified Degrees (μ)", 
        "⚙️ Fuzzy Engine Internal Calculations", 
        "📜 Fired Rules & Strengths"
    ])

    with tab_plots:
        col_t1, col_t2, col_t3 = st.columns(3)
        col_b1, col_b2 = st.columns(2)
        
        # 1. Lead Time
        fig_lt, ax_lt = plt.subplots(figsize=(4, 2.5))
        fig_lt.patch.set_facecolor('#ffffff')
        x_lt = np.linspace(0, 350, 500)
        ax_lt.plot(x_lt, [fuzzy_lead_time(x)['Rendah'] for x in x_lt], label='Rendah', color='#007AFF', linewidth=1.5)
        ax_lt.plot(x_lt, [fuzzy_lead_time(x)['Sedang'] for x in x_lt], label='Sedang', color='#f97316', linewidth=1.5)
        ax_lt.plot(x_lt, [fuzzy_lead_time(x)['Tinggi'] for x in x_lt], label='Tinggi', color='#16A34A', linewidth=1.5)
        ax_lt.axvline(lt, color='#007AFF', linestyle='--', linewidth=1.2)
        ax_lt.set_title('Lead Time (Days)', fontsize=9, fontweight='bold')
        ax_lt.set_ylabel('Membership (μ)', fontsize=8)
        ax_lt.tick_params(labelsize=7)
        ax_lt.grid(True, linestyle='--', alpha=0.3)
        ax_lt.legend(fontsize=7)
        with col_t1:
            st.pyplot(fig_lt)
            plt.close(fig_lt)
            
        # 2. ADR
        fig_adr, ax_adr = plt.subplots(figsize=(4, 2.5))
        fig_adr.patch.set_facecolor('#ffffff')
        x_adr = np.linspace(0, 400, 500)
        ax_adr.plot(x_adr, [fuzzy_adr(x)['Rendah'] for x in x_adr], label='Rendah', color='#007AFF', linewidth=1.5)
        ax_adr.plot(x_adr, [fuzzy_adr(x)['Sedang'] for x in x_adr], label='Sedang', color='#f97316', linewidth=1.5)
        ax_adr.plot(x_adr, [fuzzy_adr(x)['Tinggi'] for x in x_adr], label='Tinggi', color='#16A34A', linewidth=1.5)
        ax_adr.axvline(adr, color='#007AFF', linestyle='--', linewidth=1.2)
        ax_adr.set_title('Average Daily Rate (EUR)', fontsize=9, fontweight='bold')
        ax_adr.set_ylabel('Membership (μ)', fontsize=8)
        ax_adr.tick_params(labelsize=7)
        ax_adr.grid(True, linestyle='--', alpha=0.3)
        ax_adr.legend(fontsize=7)
        with col_t2:
            st.pyplot(fig_adr)
            plt.close(fig_adr)
            
        # 3. Special Requests
        fig_sr, ax_sr = plt.subplots(figsize=(4, 2.5))
        fig_sr.patch.set_facecolor('#ffffff')
        x_sr = np.linspace(0, 5, 500)
        ax_sr.plot(x_sr, [fuzzy_special_requests(x)['Rendah'] for x in x_sr], label='Rendah', color='#007AFF', linewidth=1.5)
        ax_sr.plot(x_sr, [fuzzy_special_requests(x)['Sedang'] for x in x_sr], label='Sedang', color='#f97316', linewidth=1.5)
        ax_sr.plot(x_sr, [fuzzy_special_requests(x)['Tinggi'] for x in x_sr], label='Tinggi', color='#16A34A', linewidth=1.5)
        ax_sr.axvline(sr, color='#007AFF', linestyle='--', linewidth=1.2)
        ax_sr.set_title('Special Requests', fontsize=9, fontweight='bold')
        ax_sr.set_ylabel('Membership (μ)', fontsize=8)
        ax_sr.tick_params(labelsize=7)
        ax_sr.grid(True, linestyle='--', alpha=0.3)
        ax_sr.legend(fontsize=7)
        with col_t3:
            st.pyplot(fig_sr)
            plt.close(fig_sr)
            
        # 4. Parking Spaces
        fig_ps, ax_ps = plt.subplots(figsize=(4, 2.5))
        fig_ps.patch.set_facecolor('#ffffff')
        x_ps = np.linspace(0, 4, 500)
        ax_ps.plot(x_ps, [fuzzy_parking_spaces(x)['Rendah'] for x in x_ps], label='Rendah', color='#007AFF', linewidth=1.5)
        ax_ps.plot(x_ps, [fuzzy_parking_spaces(x)['Tinggi'] for x in x_ps], label='Tinggi', color='#16A34A', linewidth=1.5)
        ax_ps.axvline(ps, color='#007AFF', linestyle='--', linewidth=1.2)
        ax_ps.set_title('Required Parking Spaces', fontsize=9, fontweight='bold')
        ax_ps.set_ylabel('Membership (μ)', fontsize=8)
        ax_ps.tick_params(labelsize=7)
        ax_ps.grid(True, linestyle='--', alpha=0.3)
        ax_ps.legend(fontsize=7)
        with col_b1:
            st.pyplot(fig_ps)
            plt.close(fig_ps)
            
        # 5. Previous Cancellations
        fig_pc, ax_pc = plt.subplots(figsize=(4, 2.5))
        fig_pc.patch.set_facecolor('#ffffff')
        x_pc = np.linspace(0, 10, 500)
        ax_pc.plot(x_pc, [fuzzy_previous_cancellations(x)['Rendah'] for x in x_pc], label='Rendah', color='#007AFF', linewidth=1.5)
        ax_pc.plot(x_pc, [fuzzy_previous_cancellations(x)['Tinggi'] for x in x_pc], label='Tinggi', color='#16A34A', linewidth=1.5)
        ax_pc.axvline(pc, color='#007AFF', linestyle='--', linewidth=1.2)
        ax_pc.set_title('Previous Cancellations', fontsize=9, fontweight='bold')
        ax_pc.set_ylabel('Membership (μ)', fontsize=8)
        ax_pc.tick_params(labelsize=7)
        ax_pc.grid(True, linestyle='--', alpha=0.3)
        ax_pc.legend(fontsize=7)
        with col_b2:
            st.pyplot(fig_pc)
            plt.close(fig_pc)

    with tab_degrees:
        st.markdown("#### Membership Degree (μ) for Each Input Feature")
        data_deg = {
            "Variable / Feature": ["Lead Time", "Lead Time", "Lead Time", "ADR", "ADR", "ADR", 
                         "Special Requests", "Special Requests", "Special Requests",
                         "Parking Spaces", "Parking Spaces", "Previous Cancels", "Previous Cancels"],
            "Linguistic Set": ["Rendah (Low)", "Sedang (Med)", "Tinggi (High)", "Rendah (Low)", "Sedang (Med)", "Tinggi (High)",
                               "Rendah (Low)", "Sedang (Med)", "Tinggi (High)", "Rendah (Low)", "Tinggi (High)", "Rendah (Low)", "Tinggi (High)"],
            "Degree of Membership (μ)": [
                f_lt['Rendah'], f_lt['Sedang'], f_lt['Tinggi'],
                f_adr['Rendah'], f_adr['Sedang'], f_adr['Tinggi'],
                f_sr['Rendah'], f_sr['Sedang'], f_sr['Tinggi'],
                f_ps['Rendah'], f_ps['Tinggi'],
                f_pc['Rendah'], f_pc['Tinggi']
            ]
        }
        df_deg = pd.DataFrame(data_deg)
        st.dataframe(df_deg.style.format({"Degree of Membership (μ)": "{:.4f}"}), use_container_width=True)

    with tab_details:
        st.markdown("""
        ### Fuzzy Logic Calculations Step-by-Step
        1. **Fuzzification**: Converts crisp numeric inputs to membership values in $[0,1]$ using the piecewise membership functions.
        2. **Inference (Evaluation of 15 Rules)**:
           - Conjunction AND operator: $\min(\mu_{input1}, \mu_{input2}, \dots)$
           - Mamdani Implication: Clips the output membership function using the firing strength.
           - Sugeno Implication: Firing strength is used to weight the constant consequent ($k_i$).
        3. **Defuzzification**:
           - **Mamdani (Centroid)**: Evaluated using discrete integration ($z \in [0,1]$, $\Delta z = 0.01$).
           - **Sugeno (Weighted Average)**: Calculated as $\sum (\alpha_i \times k_i) / \sum \alpha_i$.
        """)

    with tab_rules:
        st.markdown("#### Fired Rules and Consequent Mapping")
        active_rules_all = [{"id": r_id, "strength": strg, "mamdani": consequents_mamdani[r_id], "sugeno": consequents_sugeno[r_id]} 
                             for r_id, strg in alphas.items()]
        df_rules_all = pd.DataFrame(active_rules_all)
        st.dataframe(df_rules_all.style.format({"strength": "{:.4f}"}), use_container_width=True)

# 4. Bottom Grid (Degrees & Active Rules Table)
st.write("")
st.write("---")
col_bottom1, col_bottom2 = st.columns([1.1, 1.4])

with col_bottom1:
    st.markdown("<div class='section-title'>⚙️ Fuzzified Degrees (μ)</div>", unsafe_allow_html=True)
    
    # 5 columns for features
    f_cols = st.columns(5)
    
    # Feature 1: Lead Time
    with f_cols[0]:
        st.markdown(f"""
        <div style="background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; padding: 10px; text-align: center;">
            <div style="background-color: #f1f5f9; border-radius: 8px; padding: 4px; font-weight: 700; font-size: 0.75rem; color: #1e3a8a; margin-bottom: 8px;">
                Lead Time ({lt})
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_lt['Rendah'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Rendah</span>
                <span style="font-weight: 700; color: #007AFF;">{f_lt['Rendah']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_lt['Sedang'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Sedang</span>
                <span style="font-weight: 700; color: #007AFF;">{f_lt['Sedang']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_lt['Tinggi'] > 0 else 'transparent' }; border-radius: 4px;">
                <span style="font-weight: 500;">Tinggi</span>
                <span style="font-weight: 700; color: #007AFF;">{f_lt['Tinggi']:.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    # Feature 2: ADR
    with f_cols[1]:
        st.markdown(f"""
        <div style="background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; padding: 10px; text-align: center;">
            <div style="background-color: #f1f5f9; border-radius: 8px; padding: 4px; font-weight: 700; font-size: 0.75rem; color: #1e3a8a; margin-bottom: 8px;">
                ADR ({adr:.1f})
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_adr['Rendah'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Rendah</span>
                <span style="font-weight: 700; color: #007AFF;">{f_adr['Rendah']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_adr['Sedang'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Sedang</span>
                <span style="font-weight: 700; color: #007AFF;">{f_adr['Sedang']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_adr['Tinggi'] > 0 else 'transparent' }; border-radius: 4px;">
                <span style="font-weight: 500;">Tinggi</span>
                <span style="font-weight: 700; color: #007AFF;">{f_adr['Tinggi']:.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    # Feature 3: Special Requests
    with f_cols[2]:
        st.markdown(f"""
        <div style="background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; padding: 10px; text-align: center;">
            <div style="background-color: #f1f5f9; border-radius: 8px; padding: 4px; font-weight: 700; font-size: 0.75rem; color: #1e3a8a; margin-bottom: 8px;">
                Special Req. ({sr})
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_sr['Rendah'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Rendah</span>
                <span style="font-weight: 700; color: #007AFF;">{f_sr['Rendah']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_sr['Sedang'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Sedang</span>
                <span style="font-weight: 700; color: #007AFF;">{f_sr['Sedang']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_sr['Tinggi'] > 0 else 'transparent' }; border-radius: 4px;">
                <span style="font-weight: 500;">Tinggi</span>
                <span style="font-weight: 700; color: #007AFF;">{f_sr['Tinggi']:.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    # Feature 4: Parking Spaces
    with f_cols[3]:
        st.markdown(f"""
        <div style="background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; padding: 10px; text-align: center;">
            <div style="background-color: #f1f5f9; border-radius: 8px; padding: 4px; font-weight: 700; font-size: 0.75rem; color: #1e3a8a; margin-bottom: 8px;">
                Parking ({ps})
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_ps['Rendah'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Rendah</span>
                <span style="font-weight: 700; color: #007AFF;">{f_ps['Rendah']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#dcfce7' if f_ps['Tinggi'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500; color: { '#16a34a' if f_ps['Tinggi'] > 0 else 'inherit' };">Tinggi</span>
                <span style="font-weight: 700; color: #16a34a;">{f_ps['Tinggi']:.3f}</span>
            </div>
            <div style="height: 20px;"></div>
        </div>
        """, unsafe_allow_html=True)
        
    # Feature 5: Previous Cancellations
    with f_cols[4]:
        st.markdown(f"""
        <div style="background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; padding: 10px; text-align: center;">
            <div style="background-color: #f1f5f9; border-radius: 8px; padding: 4px; font-weight: 700; font-size: 0.75rem; color: #1e3a8a; margin-bottom: 8px;">
                Prev. Cancel ({pc})
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#e0f2fe' if f_pc['Rendah'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500;">Rendah</span>
                <span style="font-weight: 700; color: #007AFF;">{f_pc['Rendah']:.3f}</span>
            </div>
            <div style="font-size: 0.72rem; display: flex; justify-content: space-between; padding: 2px 4px; background-color: { '#dcfce7' if f_pc['Tinggi'] > 0 else 'transparent' }; border-radius: 4px; margin-bottom: 2px;">
                <span style="font-weight: 500; color: { '#16a34a' if f_pc['Tinggi'] > 0 else 'inherit' };">Tinggi</span>
                <span style="font-weight: 700; color: #16a34a;">{f_pc['Tinggi']:.3f}</span>
            </div>
            <div style="height: 20px;"></div>
        </div>
        """, unsafe_allow_html=True)

with col_bottom2:
    st.markdown("<div class='section-title'>📜 Fired Rules & Strengths (Top 5)</div>", unsafe_allow_html=True)
    
    # Sort active rules by strength descending
    active_rules_sorted = sorted(
        [{"id": r_id, "strength": strg, "mamdani": consequents_mamdani[r_id], "sugeno": consequents_sugeno[r_id]} 
         for r_id, strg in alphas.items() if strg > 0],
        key=lambda x: x["strength"],
        reverse=True
    )
    
    if active_rules_sorted:
        rules_html = """
        <table style="width: 100%; border-collapse: collapse; font-size: 0.8rem; background-color: white; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
            <thead>
                <tr style="background-color: #f8fafc; border-bottom: 1px solid #e2e8f0; text-align: left;">
                    <th style="padding: 6px 10px; font-weight: 600; color: #64748b; font-size: 0.75rem;">Rule ID</th>
                    <th style="padding: 6px 10px; font-weight: 600; color: #64748b; font-size: 0.75rem;">Mamdani Consequent</th>
                    <th style="padding: 6px 10px; font-weight: 600; color: #64748b; font-size: 0.75rem;">Sugeno Consequent</th>
                    <th style="padding: 6px 10px; font-weight: 600; color: #64748b; font-size: 0.75rem;" colspan="2">Firing Strength (α)</th>
                </tr>
            </thead>
            <tbody>
        """
        for r in active_rules_sorted[:5]:
            dot_color = "#16a34a" if r["mamdani"] == "Rendah" else ("#f59e0b" if r["mamdani"] == "Sedang" else "#dc2626")
            rules_html += f"""
                <tr style="border-bottom: 1px solid #e2e8f0;">
                    <td style="padding: 6px 10px; font-weight: 700; color: #1e293b;">{r["id"]}</td>
                    <td style="padding: 6px 10px;">
                        <span style="color: {dot_color}; font-size: 1rem; vertical-align: middle;">{dot_color == '#16a34a' and '✅' or (dot_color == '#f59e0b' and '⚠️' or '❗')}</span> 
                        <span style="vertical-align: middle; color: #475569;">{r["mamdani"]}</span>
                    </td>
                    <td style="padding: 6px 10px; color: #475569;">Constant ({r["sugeno"]:.2f})</td>
                    <td style="padding: 6px 10px; width: 80px;">
                        <div style="background-color: #f1f5f9; border-radius: 9999px; height: 5px; overflow: hidden; width: 80px;">
                            <div style="background-color: #007AFF; width: {r["strength"]*100}%; height: 100%; border-radius: 9999px;"></div>
                        </div>
                    </td>
                    <td style="padding: 6px 10px; text-align: right; font-weight: 700; color: #1e293b;">{r["strength"]:.4f}</td>
                </tr>
            """
        rules_html += "</tbody></table>"
        st.markdown(rules_html, unsafe_allow_html=True)
    else:
        st.info("No active rules for the current input values.")

st.markdown("""
<div style="text-align: center; margin-top: 30px; font-size: 0.75rem; color: #8e8e93;">
    ⓘ System built with Streamlit • Fuzzy Logic (Mamdani & Sugeno) from Scratch
</div>
""", unsafe_allow_html=True)

