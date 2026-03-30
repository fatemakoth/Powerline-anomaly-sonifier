import io
import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from powerline_anomaly_sonifier.src.preprocess import load_data, clean_data
from powerline_anomaly_sonifier.src.anomaly import train, predict, FEATURE_COLS
from powerline_anomaly_sonifier.src.utils import anomaly_to_sound_params, generate_tone, generate_anomaly_audio, generate_powerline_hum

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Powerline Anomaly Sonifier",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Base ── */
    .stApp {
        background: linear-gradient(135deg, #e8f4f8, #dceefb, #ede8f5, #fce8f0);
        background-attachment: fixed;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.6) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-right: 1px solid rgba(0,0,0,0.08) !important;
    }

    /* ── Main headings ── */
    h2, h3 {
        color: #4f46e5 !important;
    }

    /* ── Metric cards ── */
    div[data-testid="metric-container"] {
        background: rgba(255,255,255,0.7);
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 12px rgba(99,102,241,0.08);
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(255,255,255,0.5);
        border-bottom: 1px solid rgba(0,0,0,0.08);
        padding: 6px 6px 0;
        border-radius: 12px 12px 0 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.7);
        border-radius: 8px 8px 0 0;
        color: #6b7280;
        padding: 8px 18px;
        border: 1px solid rgba(0,0,0,0.06);
        transition: all 0.2s;
    }
    .stTabs [aria-selected="true"] {
        background: #6366f1 !important;
        color: white !important;
        border-color: #6366f1 !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #4f46e5 !important;
        border-color: #a5b4fc !important;
    }

    /* ── Buttons ── */
    .stButton > button[kind="primary"] {
        background: #6366f1 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #4f46e5 !important;
        box-shadow: 0 4px 16px rgba(99,102,241,0.35) !important;
    }

    /* ── Bill Analysis badges ── */
    .badge-normal {
        display: inline-block;
        background: #d1fae5;
        color: #065f46;
        border: 1.5px solid #34d399;
        border-radius: 999px;
        padding: 6px 22px;
        font-size: 1.1rem;
        font-weight: 700;
    }
    .badge-anomaly {
        display: inline-block;
        background: #fee2e2;
        color: #991b1b;
        border: 1.5px solid #f87171;
        border-radius: 999px;
        padding: 6px 22px;
        font-size: 1.1rem;
        font-weight: 700;
    }
    .bill-card {
        background: white;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }

    /* ── Sound mode cards ── */
    .protocol-card {
        background: rgba(255,255,255,0.7);
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 14px;
        text-align: center;
        transition: all 0.2s;
    }
    .protocol-card:hover {
        border-color: #a5b4fc !important;
        box-shadow: 0 4px 16px rgba(99,102,241,0.15);
    }

    /* ── Info card ── */
    .info-card {
        background: rgba(255,255,255,0.7);
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #f1f5f9; }
    ::-webkit-scrollbar-thumb { background: #c7d2fe; border-radius: 3px; }

    /* ── Dataframes ── */
    .stDataFrame {
        border: 1px solid rgba(0,0,0,0.06) !important;
        border-radius: 8px;
    }

    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6366f1, #f472b6) !important;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:2rem 1rem 1.5rem;">
    <h1 style="font-size:3rem; color:#1e1b4b; font-weight:800; margin-bottom:0.3rem;">
        ⚡ Powerline Anomaly Sonifier
    </h1>
    <p style="color:#4f46e5; font-size:1.1rem; margin:0;">
        Detect anomalous power consumption patterns and hear them as sound
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.divider()

    nrows = st.slider("Rows to load", 5000, 100000, 20000, step=5000,
                      help="More rows = more accurate but slower")
    contamination = st.slider("Anomaly sensitivity", 0.001, 0.1, 0.01, step=0.001,
                              help="Higher = more anomalies detected")

    st.divider()
    run = st.button("🚀 Run Anomaly Detection", use_container_width=True, type="primary")

    st.divider()
    st.markdown("""
**About**

Monitor household electricity for anomalous power consumption patterns.

1. Set the number of rows to load
2. Click **Run Anomaly Detection**
3. Explore the results across tabs

**Dataset:** UCI Household Power
**Model:** Isolation Forest
""")

# ─── Load data ───────────────────────────────────────────────────────────────
@st.cache_data
def get_data(nrows):
    raw = load_data(nrows=nrows)
    return clean_data(raw)

with st.spinner("Loading data..."):
    df = get_data(nrows)

# ─── KPI cards ──────────────────────────────────────────────────────────────
st.subheader("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("📅 Start Date", df.index.min().strftime("%d/%m/%Y"))
c2.metric("📅 End Date", df.index.max().strftime("%d/%m/%Y"))
c3.metric("📊 Total Records", f"{len(df):,}")
c4.metric("⚡ Avg Power (kW)", f"{df['Global_active_power'].mean():.3f}")

st.divider()

# ─── Run detection ──────────────────────────────────────────────────────────
if run:
    with st.spinner("Training Isolation Forest and detecting anomalies..."):
        scaler, model = train(df, contamination=contamination)
        st.session_state['scaler'] = scaler
        st.session_state['model'] = model
        st.session_state['results'] = predict(df, scaler, model)
    st.success("Anomaly detection complete!")

results = st.session_state.get('results', None)

# ─── Chart colors ────────────────────────────────────────────────────────────
colors = {"main": "#6366f1", "anomaly": "#f472b6"}

# ─── Plot layout (pastel/light) ───────────────────────────────────────────────
plot_layout = dict(
    paper_bgcolor="rgba(255,255,255,0.5)",
    plot_bgcolor="rgba(255,255,255,0.7)",
    font_color="#1e1e2e",
    xaxis=dict(gridcolor="rgba(0,0,0,0.07)", linecolor="rgba(0,0,0,0.1)"),
    yaxis=dict(gridcolor="rgba(0,0,0,0.07)", linecolor="rgba(0,0,0,0.1)"),
)

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Power Monitor",
    "🔴 Anomalies",
    "📄 Bill Analysis",
    "🎵 Sonification",
    "🔍 Insights",
    "🧪 Playground",
])

# ── Tab 1: Power Monitor ──────────────────────────────────────────────────────
with tab1:
    st.subheader("Global Active Power")

    if results is not None:
        anomalies_t1 = results[results['is_anomaly']]
        health_pct = (1 - len(anomalies_t1) / len(results)) * 100
        gh_col1, gh_col2 = st.columns(2)
        gh_col1.metric("Grid Health", f"{health_pct:.1f}%")
        gh_col2.metric("Anomalies Found", f"{len(anomalies_t1):,}")
        st.markdown("<br>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Global_active_power'],
        mode='lines', name='Power (kW)',
        line=dict(color=colors["main"], width=1.2),
        fill='tozeroy', fillcolor='rgba(99,102,241,0.08)'
    ))
    if results is not None:
        anomalies_t1 = results[results['is_anomaly']]
        fig.add_trace(go.Scatter(
            x=anomalies_t1.index, y=anomalies_t1['Global_active_power'],
            mode='markers', name='Anomaly',
            marker=dict(color=colors["anomaly"], size=5, symbol='x',
                        line=dict(color=colors["anomaly"], width=1.5))
        ))
    fig.update_layout(**plot_layout, height=400,
                      legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="rgba(0,0,0,0.08)", borderwidth=1),
                      title=dict(text="Global Active Power over Time", font=dict(color="#1e1b4b", size=14),
                                 x=0, xanchor='left'))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sub-metering Breakdown")
    fig2 = go.Figure()
    for col, color, label in [
        ('Sub_metering_1', '#f472b6', 'Kitchen'),
        ('Sub_metering_2', '#6366f1', 'Laundry'),
        ('Sub_metering_3', '#34d399', 'HVAC'),
    ]:
        fig2.add_trace(go.Scatter(x=df.index, y=df[col], mode='lines',
                                  name=label, line=dict(color=color, width=1)))
    fig2.update_layout(**plot_layout, height=300,
                       legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="rgba(0,0,0,0.08)", borderwidth=1))
    st.plotly_chart(fig2, use_container_width=True)

# ── Tab 2: Anomalies ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("Anomaly Detection Results")

    if results is None:
        st.info("Run anomaly detection first using the sidebar button to see results here.")
    else:
        anomalies = results[results['is_anomaly']]
        pct = len(anomalies) / len(results) * 100

        n1, n2, n3 = st.columns(3)
        n1.metric("Anomalies Detected", f"{len(anomalies):,}")
        n2.metric("Anomaly Rate", f"{pct:.2f}%")
        n3.metric("Avg Power at Anomaly (kW)", f"{anomalies['Global_active_power'].mean():.3f}")

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Anomalies by Hour of Day")
            anomalies_h = anomalies.copy()
            anomalies_h['hour'] = anomalies_h.index.hour
            hourly_counts = anomalies_h.groupby('hour').size().reset_index(name='count')
            fig4 = px.bar(hourly_counts, x='hour', y='count',
                          color='count',
                          color_continuous_scale=[[0,'#e0e7ff'],[0.5,colors["main"]],[1,colors["anomaly"]]])
            fig4.update_layout(**plot_layout, height=300)
            st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Anomaly Heatmap — Day × Hour")
        anomalies_h['day'] = anomalies_h.index.day_name()
        anomalies_h['count'] = 1
        pivot = anomalies_h.pivot_table(index='day', columns='hour', values='count',
                                         aggfunc='sum', fill_value=0)
        day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        pivot = pivot.reindex([d for d in day_order if d in pivot.index])
        fig5 = px.imshow(pivot,
                         color_continuous_scale=[[0,'#f5f3ff'],[0.5,'#a5b4fc'],[1,colors["anomaly"]]],
                         aspect='auto')
        fig5.update_layout(**plot_layout, height=300)
        st.plotly_chart(fig5, use_container_width=True)

        st.subheader("Top Anomaly Events")
        st.dataframe(
            anomalies[['Global_active_power']].rename(columns={'Global_active_power': 'Power (kW)'}).head(20),
            use_container_width=True
        )

# ── Tab 3: Bill Analysis ───────────────────────────────────────────────────────
with tab3:
    st.subheader("Bill Analysis")
    st.write(
        "Upload your electricity bill (PDF, image, CSV, or plain text). "
        "The model will assess whether your usage pattern represents an anomaly."
    )

    # ── helpers ──────────────────────────────────────────────────────────────

    def _extract_text_pdfplumber(file_bytes: bytes) -> str:
        """Extract all text from a PDF using pdfplumber."""
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                return "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
        except Exception as e:
            return ""

    def _extract_text_pytesseract(file_bytes: bytes) -> str:
        """Extract text from an image using pytesseract OCR."""
        try:
            import pytesseract
            from PIL import Image
            img = Image.open(io.BytesIO(file_bytes))
            return pytesseract.image_to_string(img)
        except Exception:
            return ""

    def _parse_bill_text(text: str) -> dict:
        """
        Parse key bill fields from raw text using regex.
        Handles Indian utility bills (Adani, MSEB, BESCOM etc.) and international formats.
        Returns a dict with keys: kwh, amount, billing_days (all may be None).
        """
        from datetime import datetime
        info = {"kwh": None, "amount": None, "billing_days": None}

        kwh_patterns = [
            r"units?\s+consumed[\s\n:]+(\d[\d,]*\.?\d*)",
            r"total\s+units[\s\n:]+(\d[\d,]*\.?\d*)",
            r"consumption[\s\n:]+(\d[\d,]*\.?\d*)\b",
            r"(\d[\d,]*\.?\d*)\s*k[Ww][Hh]",
            r"(?:units?\s+(?:used|billed))[:\s]+(\d[\d,]*\.?\d*)",
        ]
        for pat in kwh_patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                val = float(m.group(1).replace(",", ""))
                if val > 0:
                    info["kwh"] = val
                    break

        amount_patterns = [
            r"current\s+month(?:'?s)?\s+bill\s+(?:amount\s+)?[r₹\$£€]?\s*(\d[\d,]*\.?\d*)",
            r"\(A\)\s+current\s+month[^₹r\d]*[r₹]\s*(\d[\d,]*\.?\d*)",
            r"(?:total\s+(?:amount\s+)?due|amount\s+due|net\s+amount\s+payable)[:\s]*[r₹\$£€]?\s*(\d[\d,]*\.?\d*)",
            r"(?:total\s+bill|bill\s+amount)[:\s]*[r₹\$£€]?\s*(\d[\d,]*\.?\d*)",
            r"[r₹]\s*(\d[\d,]*\.\d{2})\b",
            r"[\$£€]\s*(\d[\d,]*\.?\d*)",
        ]
        for pat in amount_patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                val = float(m.group(1).replace(",", ""))
                if val > 0:
                    info["amount"] = val
                    break

        bill_days_m = re.search(r"bill\s+days[\s\n:]+(\d+)", text, re.IGNORECASE)
        if bill_days_m:
            info["billing_days"] = int(bill_days_m.group(1))
        else:
            period_m = re.search(
                r"bill\s+period[:\s]+(\d{1,2}[-./]\d{1,2}[-./]\d{2,4})\s*[-–to]+\s*(\d{1,2}[-./]\d{1,2}[-./]\d{2,4})",
                text, re.IGNORECASE
            )
            if period_m:
                try:
                    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%y", "%m/%d/%Y"):
                        try:
                            d1 = datetime.strptime(period_m.group(1).replace(".", "-").replace("/", "-"), fmt.replace("/", "-").replace(".", "-"))
                            d2 = datetime.strptime(period_m.group(2).replace(".", "-").replace("/", "-"), fmt.replace("/", "-").replace(".", "-"))
                            info["billing_days"] = abs((d2 - d1).days)
                            break
                        except ValueError:
                            continue
                except Exception:
                    pass
            if info["billing_days"] is None:
                for pat in [
                    r"(\d+)\s*[-\s]?day\s+(?:billing\s+)?(?:period|cycle)",
                    r"billing\s+(?:period|days)[:\s]+(\d+)\s*days?",
                ]:
                    m = re.search(pat, text, re.IGNORECASE)
                    if m:
                        info["billing_days"] = int(m.group(1))
                        break

        return info

    def _build_feature_row(kwh: float, billing_days: int, df_ref: pd.DataFrame) -> pd.DataFrame:
        medians = df_ref[FEATURE_COLS].median()
        row = medians.to_dict()
        hours = billing_days * 24.0
        estimated_kw = kwh / hours if hours > 0 else medians["Global_active_power"]
        row["Global_active_power"] = estimated_kw
        scale = estimated_kw / medians["Global_active_power"] if medians["Global_active_power"] > 0 else 1.0
        for col in ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
            row[col] = medians[col] * scale
        return pd.DataFrame([row], columns=FEATURE_COLS)

    def _explain_result(is_anomaly: bool, score: float, estimated_kw: float,
                        median_kw: float, kwh: float, billing_days: int) -> str:
        ratio = estimated_kw / median_kw if median_kw > 0 else 1.0
        period_label = f"{billing_days}-day" if billing_days else "billing"
        if is_anomaly:
            if ratio > 1.5:
                direction = f"approximately {ratio:.1f}x higher"
            elif ratio < 0.5:
                direction = f"approximately {1/ratio:.1f}x lower"
            else:
                direction = "outside the expected range"
            return (
                f"Your bill shows power usage that is **{direction}** than typical "
                f"household patterns during a {period_label} period. "
                f"The estimated average draw of **{estimated_kw:.3f} kW** "
                f"({kwh:.1f} kWh over {billing_days} days) triggered the anomaly detector. "
                f"This could indicate faulty appliances, meter errors, or unusual consumption."
            )
        else:
            return (
                f"Your bill looks **normal**. The estimated average draw of "
                f"**{estimated_kw:.3f} kW** ({kwh:.1f} kWh over {billing_days} days) "
                f"is consistent with typical household consumption patterns. "
                f"No unusual activity was detected."
            )

    # ── UI ───────────────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload bill document",
        type=["pdf", "png", "jpg", "jpeg", "csv", "txt"],
        help="Supported formats: PDF, PNG/JPG image, CSV, plain text (.txt)",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        fname = uploaded_file.name.lower()
        ext = fname.rsplit(".", 1)[-1]

        extracted_kwh = None
        extracted_amount = None
        extracted_days = None
        raw_text = None

        if ext == "pdf":
            with st.spinner("Extracting text from PDF..."):
                raw_text = _extract_text_pdfplumber(file_bytes)
            if not raw_text.strip():
                st.warning(
                    "pdfplumber could not extract text (possibly a scanned PDF). "
                    "Attempting OCR via pytesseract..."
                )
                raw_text = _extract_text_pytesseract(file_bytes)

        elif ext in ("png", "jpg", "jpeg"):
            with st.spinner("Running OCR on image..."):
                raw_text = _extract_text_pytesseract(file_bytes)
            if not raw_text.strip():
                st.error(
                    "pytesseract OCR returned no text. "
                    "Make sure Tesseract is installed (`brew install tesseract` on macOS)."
                )

        elif ext == "csv":
            try:
                bill_df = pd.read_csv(io.BytesIO(file_bytes))
                st.caption("Data preview")
                st.dataframe(bill_df.head(5), use_container_width=True)
                col_lower = {c.lower(): c for c in bill_df.columns}
                for key in ("kwh", "consumption", "units", "energy"):
                    if key in col_lower:
                        extracted_kwh = float(bill_df[col_lower[key]].iloc[0])
                        break
                for key in ("amount", "total", "bill", "charge"):
                    if key in col_lower:
                        extracted_amount = float(bill_df[col_lower[key]].iloc[0])
                        break
                for key in ("days", "billing_days", "period"):
                    if key in col_lower:
                        extracted_days = int(bill_df[col_lower[key]].iloc[0])
                        break
                raw_text = bill_df.to_csv(index=False)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

        elif ext == "txt":
            raw_text = file_bytes.decode("utf-8", errors="replace")

        if raw_text and (ext in ("pdf", "png", "jpg", "jpeg", "txt")):
            parsed = _parse_bill_text(raw_text)
            extracted_kwh = extracted_kwh or parsed["kwh"]
            extracted_amount = extracted_amount or parsed["amount"]
            extracted_days = extracted_days or parsed["billing_days"]

        st.markdown('<div class="bill-card">', unsafe_allow_html=True)
        st.markdown("**Extracted bill data — verify and correct if needed**")
        st.caption("Values auto-extracted from your document. Adjust any that look incorrect.")

        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            kwh_val = st.number_input(
                "Consumption (kWh)",
                min_value=0.0, max_value=100000.0,
                value=float(extracted_kwh) if extracted_kwh is not None else 0.0,
                step=1.0,
                help="Total electricity consumed in the billing period",
            )
        with ec2:
            amount_val = st.number_input(
                "Bill amount ($)",
                min_value=0.0, max_value=100000.0,
                value=float(extracted_amount) if extracted_amount is not None else 0.0,
                step=0.01,
                help="Total amount charged on the bill (informational only)",
            )
        with ec3:
            days_val = st.number_input(
                "Billing period (days)",
                min_value=1, max_value=365,
                value=int(extracted_days) if extracted_days is not None else 30,
                step=1,
                help="Number of days in the billing period",
            )
        st.markdown('</div>', unsafe_allow_html=True)

        analyze_btn = st.button("🔍 Analyse Bill", use_container_width=True, type="primary")

        if analyze_btn:
            if kwh_val <= 0:
                st.error("Consumption value must be greater than 0 kWh.")
            else:
                scaler = st.session_state.get('scaler', None)
                model_obj = st.session_state.get('model', None)

                if scaler is None or model_obj is None:
                    st.warning(
                        "Anomaly model not loaded yet. "
                        "Click **Run Anomaly Detection** in the sidebar first, then try again."
                    )
                else:
                    feature_row = _build_feature_row(kwh_val, int(days_val), df)
                    estimated_kw = feature_row["Global_active_power"].iloc[0]
                    median_kw = df["Global_active_power"].median()

                    pred_result = predict(feature_row, scaler, model_obj)
                    is_anomaly = bool(pred_result["is_anomaly"].iloc[0])
                    score = float(pred_result["anomaly_score"].iloc[0])

                    sound_params = anomaly_to_sound_params(score)

                    st.divider()
                    st.subheader("Analysis Result")

                    badge_col, score_col = st.columns([1, 2])
                    with badge_col:
                        if is_anomaly:
                            st.markdown(
                                '<span class="badge-anomaly">⚠ Anomaly Detected</span>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                '<span class="badge-normal">✓ Normal</span>',
                                unsafe_allow_html=True,
                            )
                    with score_col:
                        st.metric("Anomaly Score", f"{score:.4f}",
                                  help="Isolation Forest decision score. More negative = more anomalous.")

                    st.markdown('<div class="bill-card" style="margin-top:0.8rem;">', unsafe_allow_html=True)
                    explanation = _explain_result(
                        is_anomaly, score, estimated_kw, median_kw,
                        kwh_val, int(days_val)
                    )
                    st.markdown(explanation)
                    st.markdown('</div>', unsafe_allow_html=True)

                    st.subheader("Audio Signature Mapping")
                    st.caption("Anomaly severity mapped to sound frequency and amplitude.")
                    sm1, sm2, sm3 = st.columns(3)
                    sm1.metric("Frequency (Hz)", f"{sound_params['frequency']:.1f}")
                    sm2.metric("Amplitude", f"{sound_params['amplitude']:.3f}")
                    sm3.metric("Duration (s)", f"{sound_params['duration']:.3f}")
                    bill_audio = generate_tone(sound_params['frequency'], sound_params['amplitude'], sound_params['duration'])
                    st.audio(bill_audio, format="audio/wav")

                    with st.expander("Show feature vector used for prediction"):
                        st.dataframe(feature_row, use_container_width=True)

    else:
        st.markdown("""
<div class="info-card" style="text-align:center; padding:3rem 2rem;">
    <div style="font-size:3rem; margin-bottom:0.8rem; opacity:0.7;">📄</div>
    <div style="font-size:1rem; color:#4f46e5; font-weight:600; margin-bottom:6px;">
        Upload a bill document to get started
    </div>
    <div style="font-size:0.88rem; color:#6b7280; line-height:1.7;">
        Supported formats: PDF, PNG/JPG, CSV, or .txt<br>
        Make sure to run anomaly detection first (sidebar button).
    </div>
</div>
""", unsafe_allow_html=True)

# ── Tab 4: Sonification ────────────────────────────────────────────────────────
with tab4:
    st.subheader("🎵 Sonification")
    st.write("Anomalous power events converted to acoustic signatures.")

    if results is None:
        st.info("Run anomaly detection first using the sidebar button to enable sonification.")
    else:
        anomalies = results[results['is_anomaly']]
        if anomalies.empty:
            st.warning("No anomalies detected — nothing to sonify.")
        else:
            scores = anomalies['anomaly_score'].values
            params_list = [anomaly_to_sound_params(s) for s in scores]
            params_df = pd.DataFrame(params_list, index=anomalies.index)

            st.subheader("Select Sound Mode")
            mode_col1, mode_col2, mode_col3, mode_col4 = st.columns(4)
            with mode_col1:
                st.markdown("""<div class="protocol-card" style="border-color:#a78bfa;">
                <div style="font-size:2rem;">🎼</div>
                <div style="color:#7c3aed; font-size:0.9rem; font-weight:700; margin:6px 0 4px;">Cinematic</div>
                <small style="color:#6b7280; font-size:0.78rem;">Musical phrase with harmonics. Frequency rises with severity.</small>
                </div>""", unsafe_allow_html=True)
            with mode_col2:
                st.markdown("""<div class="protocol-card" style="border-color:#f87171;">
                <div style="font-size:2rem;">🚨</div>
                <div style="color:#dc2626; font-size:0.9rem; font-weight:700; margin:6px 0 4px;">Alarm</div>
                <small style="color:#6b7280; font-size:0.78rem;">Urgent pulsing alert tones. Feels like a real power fault.</small>
                </div>""", unsafe_allow_html=True)
            with mode_col3:
                st.markdown("""<div class="protocol-card" style="border-color:#34d399;">
                <div style="font-size:2rem;">💓</div>
                <div style="color:#059669; font-size:0.9rem; font-weight:700; margin:6px 0 4px;">Heartbeat</div>
                <small style="color:#6b7280; font-size:0.78rem;">Double-beat rhythm. Speeds up for severe anomalies.</small>
                </div>""", unsafe_allow_html=True)
            with mode_col4:
                st.markdown("""<div class="protocol-card" style="border-color:#fbbf24;">
                <div style="font-size:2rem;">⚡</div>
                <div style="color:#d97706; font-size:0.9rem; font-weight:700; margin:6px 0 4px;">Powerline Hum</div>
                <small style="color:#6b7280; font-size:0.78rem;">Continuous 50Hz mains hum that warps as anomalies hit.</small>
                </div>""", unsafe_allow_html=True)

            sound_mode = st.selectbox("Active mode", ["cinematic", "alarm", "heartbeat", "powerline_hum"],
                                       format_func=lambda x: {"cinematic":"🎼 Cinematic","alarm":"🚨 Alarm",
                                                               "heartbeat":"💓 Heartbeat","powerline_hum":"⚡ Powerline Hum"}[x])
            st.divider()

            ctrl1, ctrl2 = st.columns([2, 1])
            with ctrl1:
                max_tones = st.slider("Events to sonify", 5, min(150, len(scores)), min(40, len(scores)), step=5)
            with ctrl2:
                st.markdown("<br>", unsafe_allow_html=True)
                gen_btn = st.button("▶ Generate Audio", use_container_width=True, type="primary")

            if gen_btn:
                with st.spinner("Generating audio..."):
                    if sound_mode == "powerline_hum":
                        audio_bytes = generate_powerline_hum(scores[:max_tones])
                        fname = "powerline_hum.wav"
                    else:
                        audio_bytes = generate_anomaly_audio(scores[:max_tones], mode=sound_mode)
                        fname = f"anomalies_{sound_mode}.wav"
                st.session_state['son_audio'] = audio_bytes
                st.session_state['son_fname'] = fname

            if 'son_audio' in st.session_state:
                st.subheader("Audio Output")
                st.audio(st.session_state['son_audio'], format="audio/wav")
                st.download_button("⬇ Download WAV", st.session_state['son_audio'],
                                   file_name=st.session_state.get('son_fname', 'audio.wav'), mime="audio/wav")

            st.divider()

            st.subheader("Explore Individual Anomaly Event")
            sel_idx = st.slider("Select event", 0, len(scores) - 1, 0,
                                format=f"Event %d of {len(scores)}")
            sel_params = params_list[sel_idx]
            sel_score = scores[sel_idx]
            severity = np.clip(-sel_score, 0, 1)

            sev_color = "#f472b6" if severity > 0.6 else "#fbbf24" if severity > 0.3 else "#34d399"
            sev_label = "Severe" if severity > 0.6 else "Moderate" if severity > 0.3 else "Mild"
            st.markdown(f"""
            <div class="info-card" style="margin-bottom:1rem;">
                <div style="font-size:0.8rem; color:#6b7280; margin-bottom:8px;">Severity</div>
                <div style="background:#f1f5f9; border-radius:999px; height:10px; margin:4px 0 10px;">
                    <div style="background:linear-gradient(90deg, #34d399, {sev_color}); width:{severity*100:.0f}%;
                                height:10px; border-radius:999px;
                                transition:width 0.3s;"></div>
                </div>
                <span style="color:{sev_color}; font-weight:700; font-size:0.9rem;">
                    {severity*100:.1f}% — {sev_label}
                </span>
            </div>
            """, unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Frequency (Hz)", f"{sel_params['frequency']:.0f}")
            m2.metric("Amplitude", f"{sel_params['amplitude']:.2f}")
            m3.metric("Duration (s)", f"{sel_params['duration']:.2f}")

            wf_choice = st.radio("Waveform style", ["rich", "sine", "alarm", "pulse"], horizontal=True)
            single_audio = generate_tone(sel_params['frequency'], sel_params['amplitude'],
                                         max(sel_params['duration'], 0.5), waveform=wf_choice)
            st.audio(single_audio, format="audio/wav")

            import numpy as _np
            t_vis = _np.linspace(0, min(sel_params['duration'], 0.05), 500)
            y_vis = sel_params['amplitude'] * _np.sin(2 * _np.pi * sel_params['frequency'] * t_vis)
            fig_wave = go.Figure(go.Scatter(x=t_vis * 1000, y=y_vis, mode='lines',
                                            line=dict(color=sev_color, width=2), fill='tozeroy',
                                            fillcolor='rgba(99,102,241,0.08)'))
            fig_wave.update_layout(**plot_layout, height=160, margin=dict(t=10, b=10),
                                   xaxis_title="Time (ms)", yaxis_title="Amplitude",
                                   showlegend=False)
            st.plotly_chart(fig_wave, use_container_width=True)

            st.divider()

            st.subheader("Sound Parameters — All Anomaly Events")
            p1, p2, p3 = st.columns(3)
            with p1:
                fig7 = px.area(params_df, y='frequency', title='Frequency (Hz)',
                               color_discrete_sequence=[colors["main"]])
                fig7.update_layout(**plot_layout, height=220)
                st.plotly_chart(fig7, use_container_width=True)
            with p2:
                fig8 = px.area(params_df, y='amplitude', title='Amplitude',
                               color_discrete_sequence=[colors["anomaly"]])
                fig8.update_layout(**plot_layout, height=220)
                st.plotly_chart(fig8, use_container_width=True)
            with p3:
                fig9 = px.area(params_df, y='duration', title='Duration (s)',
                               color_discrete_sequence=['#34d399'])
                fig9.update_layout(**plot_layout, height=220)
                st.plotly_chart(fig9, use_container_width=True)

# ── Tab 5: Insights ───────────────────────────────────────────────────────────
with tab5:
    st.subheader("🔍 Insights")

    # ── Feature 1: Anomaly Leaderboard ────────────────────────────────────────
    st.markdown("### 🏆 Anomaly Leaderboard")
    st.write("Top 10 worst anomaly days ranked by anomaly count.")

    if results is None:
        st.info("Run anomaly detection first using the sidebar button to see the leaderboard.")
    else:
        anomalies_lb = results[results['is_anomaly']].copy()
        anomalies_lb['date'] = anomalies_lb.index.date

        daily_counts = anomalies_lb.groupby('date').size().rename('Anomaly Count')
        daily_peak = anomalies_lb.groupby('date')['Global_active_power'].max().rename('Peak Power (kW)')

        leaderboard = pd.concat([daily_counts, daily_peak], axis=1)
        leaderboard = leaderboard.sort_values('Anomaly Count', ascending=False).head(10).reset_index()
        leaderboard.rename(columns={'date': 'Date'}, inplace=True)

        rank_badges = ['🥇', '🥈', '🥉'] + [f'#{i}' for i in range(4, 11)]
        leaderboard.insert(0, 'Rank', rank_badges[:len(leaderboard)])

        leaderboard['Peak Power (kW)'] = leaderboard['Peak Power (kW)'].map(lambda x: f"{x:.3f}")

        st.dataframe(leaderboard, use_container_width=True, hide_index=True)

    st.divider()

    # ── Feature 2: Power Health Report Card ───────────────────────────────────
    st.markdown("### 📊 Power Health Report Card")
    st.write("Your household's power quality graded A–F across four dimensions.")

    def _letter_grade(val, thresholds):
        """thresholds = [(limit, grade), ...] sorted ascending by limit; last grade is F."""
        for limit, grade in thresholds:
            if val < limit:
                return grade
        return thresholds[-1][1]

    def _grade_color(grade):
        return {'A': '#16a34a', 'B': '#65a30d', 'C': '#ca8a04', 'D': '#ea580c', 'F': '#dc2626'}[grade]

    def _grade_bg(grade):
        return {'A': '#dcfce7', 'B': '#ecfccb', 'C': '#fef9c3', 'D': '#ffedd5', 'F': '#fee2e2'}[grade]

    def _grade_card(label, grade, detail):
        color = _grade_color(grade)
        bg = _grade_bg(grade)
        return f"""
<div style="background:{bg}; border:2px solid {color}; border-radius:14px;
            padding:1.2rem; text-align:center; box-shadow:0 2px 10px rgba(0,0,0,0.07);">
    <div style="font-size:2.4rem; font-weight:800; color:{color}; line-height:1;">{grade}</div>
    <div style="font-size:0.85rem; font-weight:700; color:{color}; margin-top:4px;">{label}</div>
    <div style="font-size:0.75rem; color:#374151; margin-top:6px;">{detail}</div>
</div>"""

    # Voltage Stability (always available)
    volt_std = df['Voltage'].std() if 'Voltage' in df.columns else 0.0
    volt_grade = _letter_grade(volt_std, [(1, 'A'), (2, 'B'), (3, 'C'), (5, 'D'), (999, 'F')])

    # Energy Waste (always available)
    valid_mask = df['Global_active_power'] > 0
    waste_ratio_series = df.loc[valid_mask, 'Global_reactive_power'] / df.loc[valid_mask, 'Global_active_power']
    avg_waste_ratio = waste_ratio_series.mean()
    waste_grade = _letter_grade(avg_waste_ratio, [(0.1, 'A'), (0.2, 'B'), (0.3, 'C'), (0.5, 'D'), (999, 'F')])

    # Peak Load Control (always available)
    gap_mean = df['Global_active_power'].mean()
    gap_max = df['Global_active_power'].max()
    peak_ratio = gap_max / gap_mean if gap_mean > 0 else 0.0
    peak_grade = _letter_grade(peak_ratio, [(2, 'A'), (3, 'B'), (4, 'C'), (5, 'D'), (999, 'F')])

    # Anomaly Rate (only if results available)
    if results is not None:
        anom_pct = len(results[results['is_anomaly']]) / len(results) * 100
        anom_grade = _letter_grade(anom_pct, [(1, 'A'), (3, 'B'), (5, 'C'), (10, 'D'), (100, 'F')])
        grades_all = [anom_grade, volt_grade, waste_grade, peak_grade]
    else:
        anom_grade = None
        grades_all = [volt_grade, waste_grade, peak_grade]

    # GPA calculation
    grade_points = {'A': 4.0, 'B': 3.0, 'C': 2.0, 'D': 1.0, 'F': 0.0}
    gpa = sum(grade_points[g] for g in grades_all) / len(grades_all)
    overall_grade = 'A' if gpa >= 3.7 else 'B' if gpa >= 2.7 else 'C' if gpa >= 1.7 else 'D' if gpa >= 1.0 else 'F'

    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        if anom_grade:
            st.markdown(
                _grade_card("Anomaly Rate", anom_grade, f"{anom_pct:.2f}% anomalies"),
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                _grade_card("Anomaly Rate", "?", "Run detection first"),
                unsafe_allow_html=True
            )
    with rc2:
        st.markdown(
            _grade_card("Voltage Stability", volt_grade, f"σ = {volt_std:.2f} V"),
            unsafe_allow_html=True
        )
    with rc3:
        st.markdown(
            _grade_card("Energy Waste", waste_grade, f"Reactive/Active = {avg_waste_ratio:.3f}"),
            unsafe_allow_html=True
        )
    with rc4:
        st.markdown(
            _grade_card("Peak Load Control", peak_grade, f"Max/Mean = {peak_ratio:.2f}"),
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    ov_color = _grade_color(overall_grade)
    ov_bg = _grade_bg(overall_grade)
    st.markdown(f"""
<div style="background:{ov_bg}; border:2px solid {ov_color}; border-radius:14px;
            padding:1.2rem 2rem; display:flex; align-items:center; gap:2rem;
            box-shadow:0 2px 10px rgba(0,0,0,0.07);">
    <div style="font-size:3.5rem; font-weight:800; color:{ov_color}; line-height:1;">{overall_grade}</div>
    <div>
        <div style="font-size:1rem; font-weight:700; color:{ov_color};">Overall Power Health</div>
        <div style="font-size:0.85rem; color:#374151;">GPA: {gpa:.2f} / 4.00</div>
    </div>
</div>""", unsafe_allow_html=True)

    st.divider()

    # ── Feature 3: Appliance Detective ────────────────────────────────────────
    st.markdown("### 🔍 Appliance Detective")
    st.write("Which appliances are likely responsible for anomalies?")

    if results is None:
        st.info("Run anomaly detection first using the sidebar button to enable the Appliance Detective.")
    else:
        anomalies_det = results[results['is_anomaly']].copy()

        sm1_mean = df['Sub_metering_1'].mean()
        sm2_mean = df['Sub_metering_2'].mean()
        sm3_mean = df['Sub_metering_3'].mean()

        def _detect_appliance(row):
            s1 = row['Sub_metering_1'] - sm1_mean
            s2 = row['Sub_metering_2'] - sm2_mean
            s3 = row['Sub_metering_3'] - sm3_mean
            max_spike = max(s1, s2, s3)
            threshold = 1.0  # must be at least 1 Wh above mean
            if max_spike < threshold:
                return "Other appliances (lighting/TV/computer)"
            if s1 >= s2 and s1 >= s3:
                return "Kitchen appliance (oven/microwave)"
            if s2 >= s1 and s2 >= s3:
                return "Laundry (washing machine/dryer)"
            return "HVAC/Water heater"

        anomalies_det['Suspected Appliance'] = anomalies_det.apply(_detect_appliance, axis=1)

        cause_counts = anomalies_det['Suspected Appliance'].value_counts().reset_index()
        cause_counts.columns = ['Appliance', 'Count']

        pie_colors = ['#6366f1', '#f472b6', '#34d399', '#fbbf24']
        fig_pie = px.pie(
            cause_counts, names='Appliance', values='Count',
            color_discrete_sequence=pie_colors,
            title='Anomaly Causes by Appliance'
        )
        fig_pie.update_layout(**plot_layout, height=350)
        st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("**Top 5 Most Suspicious Anomaly Events**")
        top5 = anomalies_det[['Global_active_power', 'anomaly_score', 'Suspected Appliance']].sort_values('anomaly_score').head(5)
        top5 = top5.reset_index()
        top5.rename(columns={top5.columns[0]: 'Datetime', 'Global_active_power': 'Power (kW)'}, inplace=True)
        top5['Power (kW)'] = top5['Power (kW)'].map(lambda x: f"{x:.3f}")
        st.dataframe(top5[['Datetime', 'Power (kW)', 'Suspected Appliance']],
                     use_container_width=True, hide_index=True)

    st.divider()

    # ── Feature 4: Energy Waste Calculator ────────────────────────────────────
    st.markdown("### ⚡ Energy Waste Calculator")
    st.write("Reactive power waste analysis — how much energy is being lost?")

    valid_gap = df['Global_active_power'] > 0
    waste_ratio_all = (df.loc[valid_gap, 'Global_reactive_power'] /
                       df.loc[valid_gap, 'Global_active_power'])
    avg_waste = waste_ratio_all.mean()

    # Estimate wasted kWh: reactive power over the dataset period in hours
    total_hours = len(df) / 60.0  # data is per-minute
    avg_reactive = df['Global_reactive_power'].mean()
    wasted_kwh = avg_reactive * total_hours
    monthly_hours = 30 * 24
    monthly_waste_kwh = avg_reactive * monthly_hours
    rate_per_kwh = 7  # ₹/kWh
    monthly_cost_waste = monthly_waste_kwh * rate_per_kwh

    wc1, wc2, wc3 = st.columns(3)
    wc1.metric("Avg Waste Ratio", f"{avg_waste:.3f}", help="Reactive/Active power ratio (lower is better)")
    wc2.metric("Est. Monthly Wasted kWh", f"{monthly_waste_kwh:.1f} kWh")
    wc3.metric("Est. Monthly Waste Cost", f"₹{monthly_cost_waste:.0f}",
               help="Assumes ₹7/kWh for reactive power waste")

    df_waste = df.copy()
    df_waste['hour'] = df_waste.index.hour
    valid_waste = df_waste['Global_active_power'] > 0
    df_waste.loc[valid_waste, 'waste_ratio'] = (
        df_waste.loc[valid_waste, 'Global_reactive_power'] /
        df_waste.loc[valid_waste, 'Global_active_power']
    )
    hourly_waste = df_waste.groupby('hour')['waste_ratio'].mean().reset_index()
    hourly_waste.columns = ['Hour', 'Avg Waste Ratio']

    fig_waste = px.bar(
        hourly_waste, x='Hour', y='Avg Waste Ratio',
        color='Avg Waste Ratio',
        color_continuous_scale=[[0, '#d1fae5'], [0.5, '#fbbf24'], [1, '#f472b6']],
        title='Hourly Average Energy Waste Ratio'
    )
    fig_waste.update_layout(**plot_layout, height=300)
    st.plotly_chart(fig_waste, use_container_width=True)

# ── Tab 6: Playground ─────────────────────────────────────────────────────────
with tab6:
    st.subheader("🧪 Playground")
    st.write("Explore the dataset interactively.")

    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("X axis", FEATURE_COLS, index=0)
    with col2:
        y_col = st.selectbox("Y axis", FEATURE_COLS, index=2)

    color_col = st.selectbox("Color by", ["None"] + FEATURE_COLS)

    sample = df.sample(min(3000, len(df)))

    fig10 = px.scatter(
        sample, x=x_col, y=y_col,
        color=None if color_col == "None" else sample[color_col],
        color_continuous_scale=[[0,'#e0e7ff'],[0.4,colors["main"]],[0.7,'#34d399'],[1,colors["anomaly"]]],
        opacity=0.6,
        title=f"{x_col} vs {y_col}"
    )
    fig10.update_layout(**plot_layout, height=450,
                        title=dict(font=dict(color="#1e1b4b", size=14), x=0))
    st.plotly_chart(fig10, use_container_width=True)

    st.subheader("Correlation Matrix")
    corr = df[FEATURE_COLS].corr()
    fig11 = px.imshow(corr,
                      color_continuous_scale=[[0,colors["anomaly"]],[0.5,'#f5f3ff'],[1,colors["main"]]],
                      zmin=-1, zmax=1, text_auto='.2f', aspect='auto')
    fig11.update_layout(**plot_layout, height=400)
    st.plotly_chart(fig11, use_container_width=True)

    st.subheader("Raw Data Explorer")
    st.dataframe(df.head(100), use_container_width=True)
