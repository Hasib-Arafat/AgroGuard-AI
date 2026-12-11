import streamlit as st
import pandas as pd
import numpy as np
import tempfile
import base64
import os
import sqlite3
from datetime import datetime
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from sklearn.ensemble import GradientBoostingRegressor
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# --- page config ---
st.set_page_config(
    page_title="AgroGuard AI | Smart Cold Storage",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SQLITE DATABASE SETUP (Local Persistent Storage)
# ==========================================
DB_PATH = "agroguard.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS alert_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            chamber TEXT,
            event TEXT,
            status TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS batches (
            batch_id TEXT PRIMARY KEY,
            crop_name TEXT,
            crop_code INTEGER,
            chamber TEXT,
            age_offset INTEGER,
            status TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            chamber TEXT,
            filename TEXT,
            result TEXT,
            confidence REAL
        )
    """)

    c.execute("SELECT COUNT(*) FROM alert_logs")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO alert_logs (timestamp, chamber, event, status) VALUES (?, ?, ?, ?)",
                  (datetime.now().strftime("%I:%M:%S %p"), "Chamber 01", "Database initialized & sensors calibrated", "Normal"))

    c.execute("SELECT COUNT(*) FROM batches")
    if c.fetchone()[0] == 0:
        default_batches = [
            ("BATCH-01", "Potato (Diamant)", 0, "Chamber 01", 0, "Stored"),
            ("BATCH-02", "Tomato (Red)", 1, "Chamber 02", 0, "Stored"),
            ("BATCH-03", "Potato (Older Lot)", 0, "Chamber 01", 15, "Stored"),
            ("BATCH-04", "Onion (Local)", 2, "Chamber 03", 0, "Stored")
        ]
        c.executemany("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?)", default_batches)

    conn.commit()
    conn.close()

def log_alert_db(chamber_name, event_msg, severity="Critical"):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT event FROM alert_logs ORDER BY id DESC LIMIT 1")
    last_row = c.fetchone()
    if not last_row or last_row[0] != event_msg:
        c.execute("INSERT INTO alert_logs (timestamp, chamber, event, status) VALUES (?, ?, ?, ?)",
                  (datetime.now().strftime("%I:%M:%S %p"), chamber_name, event_msg, severity))
        conn.commit()
    conn.close()

init_db()

def get_chamber_image_html(image_path="chamber.png"):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return f'<img src="data:image/png;base64,{b64}" style="width:100%; max-height:175px; object-fit:contain; border-radius:10px;"/>'
    return '<div style="height:150px; display:flex; align-items:center; justify-content:center; background:#F2EFE9; border-radius:10px; color:#78716C; font-size:12px;">[Save chamber.png in folder to display unit]</div>'

# --- Eye-Soothing Warm Off-White & Espresso CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background-color: #F7F5F0 !important;
        color: #1C1917 !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #1C1917 !important;
        border-right: 1px solid #292524;
    }
    section[data-testid="stSidebar"] * {
        color: #E7E5E4 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background-color: #292524 !important;
        border-color: #44403C !important;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(120deg, #1E1B18 0%, #2C2520 100%);
        border-radius: 14px;
        padding: 22px 26px;
        color: #FAF9F6;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 20px;
    }
    .live-pill {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
        color: #D97757;
        margin-bottom: 4px;
    }
    .hero-title {
        font-size: 23px;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }
    .hero-desc {
        font-size: 13px;
        color: #A8A29E;
        margin-top: 4px;
    }
    .status-chip {
        background-color: #292524;
        border: 1px solid #44403C;
        color: #FAF9F6;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 12px;
        font-weight: 600;
    }

    /* Warm Ivory Cards */
    .kpi-card {
        background-color: #FDFCFB;
        border: 1px solid #E7E2DA;
        border-radius: 14px;
        padding: 18px 20px;
        height: 100%;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.6px;
        color: #78716C;
        text-transform: uppercase;
    }
    .badge-ok {
        background-color: #ECFDF5;
        color: #15803D;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
    }
    .badge-warn {
        background-color: #FEF2F2;
        color: #B91C1C;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
    }
    .kpi-num {
        font-size: 28px;
        font-weight: 700;
        color: #1C1917;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 12px;
        color: #78716C;
        margin-top: 6px;
    }

    /* Fix File Uploader Contrast */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F4F1EA !important;
        border: 1.5px dashed #C7BFA9 !important;
        color: #1C1917 !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #1C1917 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1C1917 !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    /* Terracotta Action & Download Button */
    .stButton>button, .stDownloadButton>button {
        background-color: #C25E3A !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        width: 100%;
    }
    .stButton>button:hover, .stDownloadButton>button:hover {
        background-color: #A84D2D !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- ১. Scientific Post-Harvest Shelf-Life ML Model (USDA/FAO Q10) ---
@st.cache_resource
def train_shelf_life_model():
    np.random.seed(42)
    n_samples = 1800

    crop_types = np.random.choice([0, 1, 2], size=n_samples)
    temps = np.random.uniform(2.0, 35.0, size=n_samples)
    humidities = np.random.uniform(40.0, 95.0, size=n_samples)
    gases = np.random.uniform(0.0, 200.0, size=n_samples)

    days_left = []
    for c, t, h, g in zip(crop_types, temps, humidities, gases):
        if c == 0:  # Potato
            base_days, opt_t, opt_h, q10, gas_sensitivity = 115.0, 6.0, 88.0, 2.1, 0.014
        elif c == 1:  # Tomato
            base_days, opt_t, opt_h, q10, gas_sensitivity = 22.0, 11.0, 87.0, 2.4, 0.025
        else:  # Onion
            base_days, opt_t, opt_h, q10, gas_sensitivity = 150.0, 3.0, 67.0, 1.9, 0.010

        if c == 1 and t < 7.0:
            temp_factor = 1.0 + (7.0 - t) * 0.18
        else:
            temp_factor = q10 ** (max(0.0, t - opt_t) / 10.0)

        hum_penalty = 1.0 + (abs(h - opt_h) / 45.0) ** 1.6
        gas_factor = 1.0 + (g * gas_sensitivity)

        predicted = base_days / (temp_factor * hum_penalty * gas_factor)
        predicted = np.clip(predicted + np.random.normal(0, 0.6), 1.0, base_days)
        days_left.append(predicted)

    X = pd.DataFrame({'crop_code': crop_types, 'temp': temps, 'humidity': humidities, 'gas': gases})
    model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
    model.fit(X, np.array(days_left))
    return model

ml_model = train_shelf_life_model()

# --- Hybrid Computer Vision: Roboflow + HSV Lesion Verification ---
def analyze_potato_lesions(cropped_pil):
    """BLACK SPOT IN POTATO(Lesion Ratio) CALCULATION"""
    hsv = np.array(cropped_pil.convert("HSV"))
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    dark_rot = (v < 75) & (s > 35)
    green_mold = (h >= 35) & (h <= 95) & (s > 50) & (v < 160)

    lesion_pixels = np.sum(dark_rot | green_mold)
    total_pixels = max(1, hsv.shape[0] * hsv.shape[1])
    return (lesion_pixels / total_pixels) * 100.0

def run_vision_inference(pil_image, file_bytes, filename, api_key, chamber_short):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    CLIENT = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=api_key
    ).configure(InferenceConfiguration(api_key_transport="header"))

    result = CLIENT.infer(tmp_path, model_id="rotten-and-healthy-potatoes/2")
    predictions = result.get("predictions", [])

    annotated = pil_image.copy()
    draw = ImageDraw.Draw(annotated)
    final_label = "UNKNOWN"
    final_conf = 0.0

    if predictions:
        img_w, img_h = pil_image.size
        for idx, pred in enumerate(predictions):
            cx, cy, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
            x1 = max(0, int(cx - w / 2))
            y1 = max(0, int(cy - h / 2))
            x2 = min(img_w, int(cx + w / 2))
            y2 = min(img_h, int(cy + h / 2))

            crop_box = pil_image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
            lesion_pct = analyze_potato_lesions(crop_box)

            raw_lbl = pred["class"].lower()
            conf_pct = round(pred["confidence"] * 100, 1)

            if lesion_pct >= 14.0 or ("rotten" in raw_lbl and lesion_pct >= 9.0):
                verified_lbl = "ROTTEN"
                box_color = "#DC2626"
            else:
                verified_lbl = "HEALTHY"
                box_color = "#16A34A"

            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=5)
            draw.rectangle([x1, max(0, y1 - 24), x1 + 155, y1], fill=box_color)
            draw.text((x1 + 6, max(3, y1 - 20)), f"{verified_lbl} {conf_pct}%", fill="#FFFFFF")

            if idx == 0:
                final_label = verified_lbl
                final_conf = conf_pct

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO scan_history (timestamp, chamber, filename, result, confidence) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %I:%M %p"), chamber_short, filename, final_label, final_conf)
        )
        conn.commit()
        conn.close()

        if final_label == "ROTTEN":
            log_alert_db(chamber_short, f"Vision AI detected ROTTEN ({final_conf}%)", "Critical")

    return annotated, predictions, final_label, final_conf

# --- Sidebar: Navigation & Sensor Simulator ---
with st.sidebar:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:10px; padding: 4px 0 20px 0;">
        <div style="background:#C25E3A; color:white; width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:16px;">❄</div>
        <div>
            <div style="font-weight:700; font-size:16px; color:#FAF9F6; line-height:1.1;">AgroGuard AI</div>
            <div style="font-size:10px; letter-spacing:1px; color:#A8A29E;">SMART COLD STORAGE</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Overview & Monitoring", "Spoilage Vision AI", "FEFO Dispatch Priority"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#292524; margin:18px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:10px; font-weight:700; letter-spacing:1px; color:#A8A29E; margin-bottom:8px;'>IOT SENSOR SIMULATOR</div>", unsafe_allow_html=True)
    
    chamber = st.selectbox("Select Chamber", ["Chamber 01 (Potato)", "Chamber 02 (Tomato)", "Chamber 03 (Onion)"])
    
    if "Potato" in chamber:
        crop_code, opt_guide, urgent_threshold = 0, "4.0°C – 8.0°C | 85–90% RH", 20
    elif "Tomato" in chamber:
        crop_code, opt_guide, urgent_threshold = 1, "10.0°C – 12.0°C | 85% RH", 6
    else:
        crop_code, opt_guide, urgent_threshold = 2, "2.0°C – 4.0°C | 65–70% RH", 25

    temp = st.slider("Temperature (°C)", 2.0, 35.0, 6.0, 0.5)
    humidity = st.slider("Humidity (%)", 40, 95, 84)
    gas = st.slider("Ethylene Gas (ppm)", 0, 200, 15)

    st.markdown("<hr style='border-color:#292524; margin:18px 0;'>", unsafe_allow_html=True)
    st.caption("Storage: SQLite Local Persistent DB (agroguard.db)")

input_features = pd.DataFrame([[crop_code, temp, humidity, gas]], columns=['crop_code', 'temp', 'humidity', 'gas'])
predicted_days = max(1, int(round(ml_model.predict(input_features)[0])))
cooling_on = temp > 10.0

short_chamber = chamber.split(" ")[0] + " " + chamber.split(" ")[1]
if gas > 60 or temp > 16:
    log_alert_db(short_chamber, f"High Spoilage Risk (Temp: {temp}°C, Gas: {gas} ppm)", "Critical")

# ---  Hero Header ---
st.markdown(f"""
<div class="hero-card">
    <div>
        <div class="live-pill">● AI MONITORING & SQLITE DB ACTIVE &nbsp;|&nbsp; {chamber.upper()}</div>
        <div class="hero-title">Smart Cold Storage & Spoilage Prevention</div>
        <div class="hero-desc">Real-time environment simulation, computer vision quality grading, and automated FEFO shelf-life prediction.</div>
    </div>
    <div class="status-chip">Cooling Unit: {"AUTO-ON" if cooling_on else "STANDBY"}</div>
</div>
""", unsafe_allow_html=True)

if gas > 60 or temp > 16:
    st.error("🚨 CRITICAL ALERT: High spoilage risk detected! Cooling boosted & batch marked for urgent FEFO release.")

# ==========================================
# PAGE 1: OVERVIEW & MONITORING
# ==========================================
if page == "Overview & Monitoring":
    k1, k2, k3, k4 = st.columns(4, gap="medium")

    with k1:
        t_badge = '<span class="badge-warn">High Temp</span>' if temp > 12 else '<span class="badge-ok">Optimal</span>'
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">TEMPERATURE</span>{t_badge}</div>
            <div class="kpi-num">{temp}°C</div>
            <div class="kpi-sub">Ideal: {opt_guide.split('|')[0]}</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        h_badge = '<span class="badge-ok">Balanced</span>' if 65 <= humidity <= 90 else '<span class="badge-warn">Check RH</span>'
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">HUMIDITY</span>{h_badge}</div>
            <div class="kpi-num">{humidity}%</div>
            <div class="kpi-sub">Ideal: {opt_guide.split('|')[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        g_badge = '<span class="badge-warn">Elevated</span>' if gas > 50 else '<span class="badge-ok">Safe</span>'
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">ETHYLENE GAS</span>{g_badge}</div>
            <div class="kpi-num">{gas} <span style="font-size:16px; color:#78716C;">ppm</span></div>
            <div class="kpi-sub">Spoilage threshold: 50 ppm</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        s_badge = '<span class="badge-warn">Urgent FEFO</span>' if predicted_days <= urgent_threshold else '<span class="badge-ok">Healthy</span>'
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">PREDICTED SHELF-LIFE</span>{s_badge}</div>
            <div class="kpi-num">{predicted_days} <span style="font-size:16px; color:#78716C;">days</span></div>
            <div class="kpi-sub">USDA Q10 ML Kinetics</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    m1, m2, m3 = st.columns([1.2, 0.95, 1.15], gap="medium")

    with m1:
        with st.container(border=True):
            st.markdown("<div style='font-size:11px; font-weight:700; color:#78716C; letter-spacing:0.6px;'>SIMULATED TELEMETRY TREND</div>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:16px; font-weight:700; color:#1C1917; margin-bottom:6px;'>Chamber Temperature Curve</div>", unsafe_allow_html=True)
            
            hours = ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "Now"]
            np.random.seed(42)
            t_vals = list(np.round(np.random.normal(loc=max(4.0, temp - 1.2), scale=0.6, size=6), 1)) + [temp]
            
            fig = go.Figure(go.Scatter(
                x=hours, y=t_vals,
                mode='lines+markers',
                fill='tozeroy',
                line=dict(color='#C25E3A', width=3, shape='spline'),
                fillcolor='rgba(194, 94, 58, 0.12)',
                marker=dict(size=7, color='#C25E3A')
            ))
            fig.update_layout(
                height=215,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="#FDFCFB",
                plot_bgcolor="#FDFCFB",
                xaxis=dict(showgrid=False, tickfont=dict(size=11, color='#78716C')),
                yaxis=dict(showgrid=True, gridcolor='#EFECE6', tickfont=dict(size=11, color='#78716C'))
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with m2:
        img_html = get_chamber_image_html("chamber.png")
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">ACTIVE COLD CHAMBER</span>
                <span class="badge-ok">Simulated</span>
            </div>
            <div style="font-size:15px; font-weight:700; color:#1C1917; margin-bottom:10px;">{chamber}</div>
            {img_html}
            <div style="display:flex; justify-content:space-between; margin-top:12px; font-size:12px; color:#57534E; border-top:1px solid #EFECE6; padding-top:8px;">
                <span>Cooling: <b>{"ON (Active)" if cooling_on else "OFF (Optimal)"}</b></span>
                <span>Target: <b>{opt_guide.split('|')[0]}</b></span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        with st.container(border=True):
            st.markdown("<div style='font-size:11px; font-weight:700; color:#78716C; letter-spacing:0.6px;'>SQLITE PERSISTENT LOG</div>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:16px; font-weight:700; color:#1C1917; margin-bottom:8px;'>Live Alert & Event Log</div>", unsafe_allow_html=True)
            conn = sqlite3.connect(DB_PATH)
            log_df = pd.read_sql_query("SELECT timestamp AS Time, chamber AS Chamber, event AS Event, status AS Status FROM alert_logs ORDER BY id DESC LIMIT 6", conn)
            conn.close()
            st.dataframe(log_df, use_container_width=True, hide_index=True, height=205)

# ==========================================
# PAGE 2: SPOILAGE VISION AI
# ==========================================
elif page == "Spoilage Vision AI":
    ROBOFLOW_API_KEY = "6GTMywVrqlGVt2HMS52U"
    if "vision_mode" not in st.session_state:
        st.session_state.vision_mode = "upload"

    v_left, v_right = st.columns([1, 1.25], gap="large")

    with v_left:
        with st.container(border=True):
            st.markdown("#### Sample Input Source")

            btn_c1, btn_c2 = st.columns(2, gap="small")
            with btn_c1:
                if st.button("📁 Upload Image(s)", key="btn_mode_upload"):
                    st.session_state.vision_mode = "upload"
            with btn_c2:
                if st.button("📷 Live Camera", key="btn_mode_camera"):
                    st.session_state.vision_mode = "camera"

            st.markdown("<hr style='border-color:#EFECE6; margin:12px 0;'>", unsafe_allow_html=True)

            uploaded_files = None
            run_upload_scan = False
            cam_photo = None

            if st.session_state.vision_mode == "upload":
                st.caption("Select one or multiple produce photos to inspect quality and calculate Batch Health Score.")
                uploaded_files = st.file_uploader(
                    "Drop JPG/PNG images",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    label_visibility="collapsed"
                )
                if uploaded_files:
                    run_upload_scan = st.button("Run Quality Inspection", key="btn_run_scan")
            else:
                st.caption("Use laptop camera (prototype for future ESP32-CAM / IoT Vision sensor) to capture & scan live.")
                cam_photo = st.camera_input("Capture sample frame", label_visibility="collapsed")

    with v_right:
        with st.container(border=True):
            st.markdown("#### AI Quality Inspection Result")

            if cam_photo is not None:
                with st.spinner("Analyzing live camera frame..."):
                    orig_cam = Image.open(cam_photo).convert("RGB")
                    ann_cam, preds, lbl, conf = run_vision_inference(
                        orig_cam, cam_photo.getvalue(), "live_camera_capture.jpg", ROBOFLOW_API_KEY, short_chamber
                    )
                    ic, rc = st.columns([1.2, 1])
                    with ic:
                        st.image(ann_cam, use_container_width=True)
                    with rc:
                        st.markdown("**Source:** `Live Camera`")
                        st.markdown(f"**Unit:** `{short_chamber}`")
                        if preds:
                            if "rotten" in lbl.lower():
                                st.error(f"**SPOILED ({lbl})**\n\nConfidence: {conf}%\n\nAction: Quarantine immediately.")
                            else:
                                st.success(f"**HEALTHY ({lbl})**\n\nConfidence: {conf}%\n\nAction: Approved for storage.")
                        else:
                            st.warning("No produce clearly detected. Move sample closer.")

            elif uploaded_files and run_upload_scan:
                with st.spinner(f"Scanning {len(uploaded_files)} sample(s)..."):
                    healthy_count, rotten_count = 0, 0
                    annotated_results = []

                    for f in uploaded_files:
                        orig = Image.open(f).convert("RGB")
                        ann_img, preds, lbl, conf = run_vision_inference(
                            orig, f.getvalue(), f.name, ROBOFLOW_API_KEY, short_chamber
                        )
                        if "rotten" in lbl.lower():
                            rotten_count += 1
                        elif preds:
                            healthy_count += 1
                        annotated_results.append((f.name, ann_img, lbl, conf))

                    total_valid = healthy_count + rotten_count
                    if total_valid > 0 and len(uploaded_files) > 1:
                        health_score = round((healthy_count / total_valid) * 100, 1)
                        if health_score < 70:
                            st.error(f"**BATCH HEALTH SCORE: {health_score}%** ({healthy_count} Healthy, {rotten_count} Spoiled)")
                        else:
                            st.success(f"**BATCH HEALTH SCORE: {health_score}%** ({healthy_count} Healthy, {rotten_count} Spoiled)")
                    elif total_valid == 1:
                        _, _, single_lbl, single_conf = annotated_results[0]
                        if "rotten" in single_lbl.lower():
                            st.error(f"**SPOILED ({single_lbl})** — {single_conf}% confidence")
                        else:
                            st.success(f"**HEALTHY ({single_lbl})** — {single_conf}% confidence")

                    cols = st.columns(min(2, len(annotated_results)))
                    for idx, (fname, a_img, lbl, conf) in enumerate(annotated_results):
                        with cols[idx % len(cols)]:
                            st.image(a_img, caption=f"{fname} • {lbl} ({conf}%)", use_container_width=True)

            elif uploaded_files:
                st.info(f"{len(uploaded_files)} image(s) selected. Click **Run Quality Inspection** on the left panel.")
            else:
                st.info("Select an image or capture via camera on the left panel to view bounding-box diagnostics.")

    st.write("")
    with st.expander("View Saved AI Inspection Logs (SQLite Database)", expanded=False):
        conn = sqlite3.connect(DB_PATH)
        scan_df = pd.read_sql_query(
            "SELECT timestamp AS Timestamp, chamber AS Chamber, filename AS Sample_File, result AS AI_Result, confidence AS Confidence_Pct FROM scan_history ORDER BY id DESC LIMIT 15",
            conn
        )
        conn.close()
        if not scan_df.empty:
            st.dataframe(scan_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No scans recorded in database yet.")

# ==========================================
# PAGE 3: FEFO DISPATCH PRIORITY
# ==========================================
elif page == "FEFO Dispatch Priority":
    with st.container(border=True):
        st.markdown("#### Automated FEFO (First-Expired, First-Out) Release Priority")
        st.caption("Batches are dynamically ranked using live ML shelf-life predictions and stored persistently in SQLite.")

        conn = sqlite3.connect(DB_PATH)
        stored_batches = pd.read_sql_query("SELECT * FROM batches WHERE status = 'Stored'", conn)
        conn.close()

        if not stored_batches.empty:
            rows = []
            for _, row in stored_batches.iterrows():
                pred_val = ml_model.predict(pd.DataFrame([[row["crop_code"], temp, humidity, gas]], columns=['crop_code', 'temp', 'humidity', 'gas']))[0]
                rem_days = max(1, int(round(pred_val)) - row["age_offset"])
                
                thresh = 20 if row["crop_code"] == 0 else (6 if row["crop_code"] == 1 else 25)
                action = "Urgent Release" if rem_days <= thresh else ("Priority Dispatch" if rem_days <= thresh * 2 else "Optimal Hold")
                
                rows.append({
                    "Batch ID": row["batch_id"],
                    "Crop Type": f"{row['crop_name']} ({row['chamber']})",
                    "Days": rem_days,
                    "Predicted Shelf-Life": f"{rem_days} Days",
                    "Recommended Action": action
                })

            fefo_df = pd.DataFrame(rows).sort_values(by="Days").reset_index(drop=True)
            display_df = fefo_df[["Batch ID", "Crop Type", "Predicted Shelf-Life", "Recommended Action"]]
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            csv_data = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download FEFO Dispatch Report (CSV)",
                data=csv_data,
                file_name=f"AgroGuard_FEFO_Report_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        else:
            st.info("All stored batches have been dispatched! Add a new batch below.")

    st.write("")
    b_add, b_disp = st.columns(2, gap="medium")

    with b_add:
        with st.container(border=True):
            st.markdown("#### Add New Storage Batch")
            with st.form("add_batch_form", clear_on_submit=True):
                new_id = st.text_input("Batch ID", placeholder="e.g., BATCH-05")
                new_crop = st.selectbox("Crop Type", ["Potato (Diamant)", "Tomato (Red)", "Onion (Local)"])
                new_age = st.number_input("Days Already Stored", min_value=0, max_value=90, value=0)
                submitted = st.form_submit_button("Save Batch to Database")
                if submitted and new_id:
                    c_code = 0 if "Potato" in new_crop else (1 if "Tomato" in new_crop else 2)
                    ch_name = "Chamber 01" if c_code == 0 else ("Chamber 02" if c_code == 1 else "Chamber 03")
                    try:
                        conn = sqlite3.connect(DB_PATH)
                        c = conn.cursor()
                        c.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, 'Stored')", (new_id.upper(), new_crop, c_code, ch_name, new_age))
                        conn.commit()
                        conn.close()
                        log_alert_db(ch_name, f"New batch {new_id.upper()} ({new_crop}) added to storage", "Normal")
                        st.success(f"Batch {new_id.upper()} saved to database!")
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("Batch ID already exists! Use a unique ID.")

    with b_disp:
        with st.container(border=True):
            st.markdown("#### Dispatch / Release Batch")
            if not stored_batches.empty:
                disp_id = st.selectbox("Select Batch to Release", stored_batches["batch_id"].tolist())
                if st.button("Mark as Dispatched"):
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    c.execute("UPDATE batches SET status = 'Dispatched' WHERE batch_id = ?", (disp_id,))
                    conn.commit()
                    conn.close()
                    log_alert_db("Dispatch", f"Batch {disp_id} released under FEFO protocol", "Normal")
                    st.success(f"{disp_id} marked as dispatched!")
                    st.rerun()
            else:
                st.caption("No active batches available for dispatch.")