import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from datetime import datetime, time

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Sleep Quality Predictor",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CALM THEME (CSS) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Poppins', sans-serif;
    }

    .main {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #ffffff;
    }

    /* Glassmorphism Container */
    .glass-container {
        background: rgba(255, 255, 255, 0.07);
        backdrop-filter: blur(15px);
        border-radius: 28px;
        padding: 3rem;
        border: 1px solid rgba(255, 255, 255, 0.15);
        margin-bottom: 2rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
    }

    /* Ultra-Attractive Animated Header */
    .header-container {
        text-align: center;
        padding: 40px 0;
        margin-bottom: 20px;
    }

    .main-title {
        font-size: 4.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(120deg, #a29bfe, #6c5ce7, #ff7675, #fab1a0);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shine 5s linear infinite;
        filter: drop-shadow(0px 10px 20px rgba(108, 92, 231, 0.4));
        margin-bottom: 5px !important;
    }

    @keyframes shine {
        to { background-position: 200% center; }
    }

    .subtitle {
        color: #b2bec3;
        font-size: 1.4rem;
        font-weight: 400;
        letter-spacing: 2px;
        text-transform: uppercase;
        opacity: 0.9;
    }

    /* Stress Legend Styling */
    .stress-legend {
        font-size: 0.9rem;
        color: #dfe6e9;
        line-height: 1.6;
        margin-top: 15px;
        padding: 15px;
        background: rgba(108, 92, 231, 0.15);
        border-left: 5px solid #ff7675;
        border-radius: 12px;
    }
    
    .legend-item {
        display: inline-block;
        margin-right: 20px;
        font-weight: 500;
        padding: 5px 0;
    }

    /* Primary Predict Button */
    .stButton>button {
        width: 100%;
        border-radius: 15px;
        height: 4em;
        background: linear-gradient(45deg, #6c5ce7, #a29bfe, #6c5ce7);
        background-size: 200% auto;
        color: white;
        border: none;
        font-weight: 700;
        font-size: 1.2rem;
        transition: all 0.4s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton>button:hover {
        transform: translateY(-5px);
        background-position: right center;
        box-shadow: 0 15px 30px rgba(108, 92, 231, 0.6);
    }

    /* Result Styling */
    .result-card {
        padding: 30px;
        border-radius: 24px;
        text-align: center;
        margin-top: 25px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }

    .result-good { background: rgba(46, 204, 113, 0.2); border: 2px solid #2ecc71; color: #2ecc71; }
    .result-average { background: rgba(241, 196, 15, 0.2); border: 2px solid #f1c40f; color: #f1c40f; }
    .result-poor { background: rgba(231, 76, 60, 0.2); border: 2px solid #e74c3c; color: #e74c3c; }

    .quote-text {
        font-style: italic;
        font-size: 0.85rem;
        display: block;
        margin-top: 8px;
        opacity: 0.8;
    }

    h3 { color: #ffffff !important; font-weight: 600 !important; margin-bottom: 20px !important; }
    </style>
    """, unsafe_allow_html=True)

# --- HELPER: GENERATE 12-HOUR TIME OPTIONS ---
def get_time_options():
    times = []
    for h in range(24):
        for m in [0, 30]:
            t = time(h, m)
            times.append(t.strftime("%I:%M %p"))
    return times

time_options = get_time_options()

# --- BACKEND: MACHINE LEARNING LOGIC ---
@st.cache_resource
def train_sleep_model():
    """Trains a RandomForestClassifier using optimized Sleep Health patterns."""
    try:
        df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')
        df.columns = [c.strip() for c in df.columns]
        
        if 'Quality of Sleep' in df.columns and 'Sleep Quality' not in df.columns:
            df['Sleep Quality'] = df['Quality of Sleep'].apply(lambda x: 'Good' if x >= 8 else ('Average' if x >= 6 else 'Poor'))
        
        if 'Physical Activity Level' not in df.columns and 'Daily Steps' in df.columns:
            df['Physical Activity Level'] = df['Daily Steps'] / 100 
            
    except Exception:
        np.random.seed(42)
        n = 2000
        dur = np.random.uniform(4.0, 10.0, n)
        act = np.random.uniform(0, 120, n)
        str_lvl = np.random.randint(0, 11, n)
        
        score = (dur * 12) + (act * 0.2) - (str_lvl * 6) + np.random.normal(0, 4, n)
        qual = []
        for s in score:
            if s > 75: qual.append("Good")
            elif s > 50: qual.append("Average")
            else: qual.append("Poor")
            
        df = pd.DataFrame({
            'Sleep Duration': dur,
            'Physical Activity Level': act,
            'Stress Level': str_lvl,
            'Sleep Quality': qual
        })

    le = LabelEncoder()
    df['Quality_Enc'] = le.fit_transform(df['Sleep Quality'])
    X = df[['Sleep Duration', 'Physical Activity Level', 'Stress Level']]
    y = df['Quality_Enc']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    clf.fit(X_train, y_train)
    
    return clf, le

model, label_encoder = train_sleep_model()

# --- SESSION STATE ---
if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=['Date', 'Hours', 'Bedtime', 'WakeTime', 'Result'])

# --- UI HEADER ---
st.markdown("""
    <div class="header-container">
        <h1 class="main-title">🌙 Sleep Quality Predictor</h1>
        <p class="subtitle">Next-Generation AI for a Restorative Night</p>
    </div>
""", unsafe_allow_html=True)

# --- USER INPUT SECTION ---
with st.container():
    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💤 Nightly Habits")
        sleep_dur = st.number_input("Sleep Duration (Hours)", 0.0, 24.0, 7.5, step=0.1)
        
        # Bedtime and Wakeup in 12-hour format via Selectbox for consistency
        bed_str = st.selectbox("Bedtime (12h format)", options=time_options, index=time_options.index("10:30 PM"))
        wake_str = st.selectbox("Wake-up Time (12h format)", options=time_options, index=time_options.index("06:30 AM"))
        
        caffeine = st.selectbox("Caffeine Consumption", ["None", "Low", "Moderate", "High"])

    with col2:
        st.subheader("🏃 Daily Activity")
        exercise_mins = st.number_input("Exercise Duration (Minutes)", 0, 300, 45)
        screen_time = st.number_input("Screen Time Before Bed (Minutes)", 0, 480, 60)
        
        # Stress Level with Detailed Funny Emoji Legend
        stress_val = st.slider("Current Stress Level (0-10)", 0, 10, 4)
        st.markdown("""
            <div class="stress-legend">
                <b>The Vibe Check (Stress Scale):</b><br>
                <span class="legend-item">🦄 0-2: Pure Zen</span>
                <span class="legend-item">🐢 3-4: Low Chilling</span>
                <span class="legend-item">🫠 5-6: Slightly Melting</span>
                <span class="legend-item">🧨 7-8: Ticking Bomb</span>
                <span class="legend-item">🧟 9-10: The Walking Dead</span>
            </div>
        """, unsafe_allow_html=True)
        
        mood = st.selectbox("Current Mood", ["Happy", "Calm", "Anxious", "Stressed", "Tired"])
        interruptions = st.radio("Frequent Sleep Interruptions?", ["No", "Yes"], horizontal=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- ACTION BUTTONS ---
btn_c1, btn_c2 = st.columns(2)
with btn_c1:
    predict_clicked = st.button("Analyze My Sleep 🚀", type="primary")
with btn_c2:
    if st.button("Reset Dashboard 🔄"):
        st.rerun()

# --- OUTPUT LOGIC ---
if predict_clicked:
    input_arr = np.array([[sleep_dur, exercise_mins, stress_val]])
    pred_idx = model.predict(input_arr)[0]
    prediction = label_encoder.inverse_transform([pred_idx])[0]
    
    st.write("---")
    
    if prediction == 'Good':
        st.markdown(f'<div class="result-card result-good"><h2>Predicted Status: {prediction}</h2><p>Brilliant! Your lifestyle is perfectly optimized for peak recovery.</p></div>', unsafe_allow_html=True)
    elif prediction == 'Average':
        st.markdown(f'<div class="result-card result-average"><h2>Predicted Status: {prediction}</h2><p>Balanced. Minor tweaks in screen time or meditation could elevate your rest.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-card result-poor"><h2>Predicted Status: {prediction}</h2><p>Attention Needed: Your current routine is significantly impacting your recovery levels.</p></div>', unsafe_allow_html=True)

    # Actionable Insights with Quotes
    st.subheader("💡 AI Recommendations")
    i_col1, i_col2, i_col3 = st.columns(3)
    
    with i_col1:
        if screen_time > 45: 
            st.info("📱 **Screen Habits:** Reduce blue light 45 mins before bed.\n\n*\"Your eyes need a break from the glow to let your mind know it's time to let go.\"*")
        else: 
            st.success("✅ Perfect screen hygiene!\n\n*\"The digital world can wait; your dreams cannot.\"*")
            
    with i_col2:
        if exercise_mins < 30: 
            st.info("🏃 **Activity:** Try adding 20 mins of light walking today.\n\n*\"The only bad workout is the one that didn't happen.\"*")
        else: 
            st.success("✅ Great active lifestyle!\n\n*\"A tired body leads to a quiet mind.\"*")
            
    with i_col3:
        if stress_val > 6: 
            st.info("🧘 **Stress Management:** Practice 4-7-8 breathing for 5 minutes.\n\n*\"Peace is a result of retraining your mind to process life as it is.\"*")
        else: 
            st.success("✅ Stress levels are optimal!\n\n*\"Within you, there is a stillness and a sanctuary to which you can retreat at any time.\"*")

    # Log to History
    new_data = {'Date': datetime.now().strftime("%Y-%m-%d %H:%M"), 'Hours': sleep_dur, 'Bedtime': bed_str, 'WakeTime': wake_str, 'Result': prediction}
    st.session_state.history = pd.concat([st.session_state.history, pd.DataFrame([new_data])], ignore_index=True)

# --- HISTORY ---
st.write("---")
st.subheader("📊 Recovery Trends & Analytics")
if not st.session_state.history.empty:
    trend_col, table_col = st.columns([2, 1])
    with trend_col:
        plot_df = st.session_state.history.copy()
        plot_df['Score'] = plot_df['Result'].map({"Good": 3, "Average": 2, "Poor": 1})
        st.line_chart(plot_df.set_index('Date')['Score'])
    with table_col:
        st.dataframe(st.session_state.history.tail(5), use_container_width=True)
else:
    st.info("Start tracking to visualize your sleep health trends.")

st.markdown('<div style="text-align: center; color: #b2bec3; padding-top: 60px; font-size: 0.9rem; border-top: 1px solid rgba(255,255,255,0.1);">Sleep Predictor | Powered by Neural Insights | 💜 </div>', unsafe_allow_html=True)