import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from model import train_model, predict_churn

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
* { font-family: 'Space Grotesk', sans-serif !important; }
.stApp { background-color: #0a0a0a; }
#MainMenu, footer, header { visibility: hidden; }
.hero {
    background: linear-gradient(135deg, #1a0000 0%, #0a0a0a 60%);
    border: 1px solid #ff3333;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
}
.hero h1 { font-size: 2.5rem; font-weight: 700; color: #ffffff; margin: 0; }
.hero h1 span { color: #ff3333; }
.hero p { color: #888; font-size: 1rem; margin-top: 0.5rem; margin-bottom: 0; }
.step-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1.5rem 0; }
.step-card { background: #111; border: 1px solid #222; border-radius: 12px; padding: 1.5rem; }
.step-num { font-size: 2rem; font-weight: 700; color: #ff3333; opacity: 0.5; }
.step-title { font-size: 1rem; font-weight: 600; color: #fff; margin: 0.5rem 0 0.3rem; }
.step-desc { font-size: 0.85rem; color: #666; }
.upload-label { font-size: 1rem; font-weight: 600; color: #fff; margin: 1.5rem 0 0.5rem; border-left: 3px solid #ff3333; padding-left: 10px; }
.red-divider { height: 1px; background: linear-gradient(to right, #ff3333, transparent); margin: 1.5rem 0; }
.section-title { font-size: 1.1rem; font-weight: 600; color: #fff; margin: 1.5rem 0 0.5rem; border-left: 3px solid #ff3333; padding-left: 10px; }
[data-testid="stMetric"] { background: #111 !important; border: 1px solid #222 !important; border-radius: 12px !important; padding: 1rem !important; }
[data-testid="stMetricLabel"] { color: #666 !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: #fff !important; font-size: 1.8rem !important; font-weight: 700 !important; }
[data-testid="stSidebar"] { display: none !important; }
[data-testid="stExpander"] { background: #111 !important; border: 1px solid #222 !important; border-radius: 12px !important; }
[data-testid="stFileUploaderDropzone"] {
    background: #111 !important;
    border: 1.5px dashed #ff3333 !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #ff3333 !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.4rem 1.5rem !important;
    min-width: 120px !important;
}
[data-testid="stFileUploaderDropzone"] button span {
    display: none !important;
}
[data-testid="stFileUploaderDropzone"] button::after {
    content: "Browse File" !important;
}
</style>
""", unsafe_allow_html=True)

# HERO
st.markdown("""
<div class="hero">
    <h1>CUSTOMER <span>CHURN</span> PREDICTOR</h1>
    <p>Upload customer data → XGBoost trains instantly → See who's leaving before they do.</p>
</div>
""", unsafe_allow_html=True)

# STEP CARDS
st.markdown("""
<div class="step-grid">
    <div class="step-card">
        <div class="step-num">01</div>
        <div class="step-title">Upload CSV</div>
        <div class="step-desc">Upload your customer dataset below. Must include a Churn column (0 or 1).</div>
    </div>
    <div class="step-card">
        <div class="step-num">02</div>
        <div class="step-title">Auto Train</div>
        <div class="step-desc">XGBoost model trains automatically on your data in seconds.</div>
    </div>
    <div class="step-card">
        <div class="step-num">03</div>
        <div class="step-title">Get Predictions</div>
        <div class="step-desc">See churn probability for every customer with full explainability.</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

# UPLOAD
st.markdown('<div class="upload-label">📁 Upload Customer Data</div>', unsafe_allow_html=True)
col1, col2 = st.columns([4, 1])
with col1:
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
with col2:
    with open("sample_data.csv", "rb") as f:
        st.download_button("⬇️ Sample CSV", f, "sample_data.csv", "text/csv")

if uploaded_file is None:
    st.markdown("""
    <div style="text-align:center;padding:3rem 2rem">
        <div style="font-size:0.9rem;color:#333">No file uploaded yet — use the uploader above</div>
    </div>
    """, unsafe_allow_html=True)

else:
    df = pd.read_csv(uploaded_file)

    if 'Churn' not in df.columns:
        st.error("❌ Your CSV must have a 'Churn' column with values 0 or 1")
        st.stop()

    st.markdown(f"""
    <div style="background:#002a14;border:1px solid #00ff88;border-radius:10px;padding:10px 16px;margin:1rem 0;display:inline-block">
        <span style="color:#00ff88;font-weight:600;font-size:0.9rem">✓ LOADED — {len(df)} rows · {len(df.columns)} columns</span>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("👀 Preview Raw Data"):
        st.dataframe(df.head(20), use_container_width=True)

    st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

    with st.spinner("Training XGBoost model..."):
        model, metrics = train_model(df)

    cm = metrics['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()

    st.markdown('<div class="section-title">MODEL PERFORMANCE</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Accuracy", f"{metrics['accuracy']}%")
    with col2:
        st.metric("📊 ROC AUC", f"{metrics['roc_auc']}%")
    with col3:
        st.metric("✅ Churners Caught", f"{tp}")
    with col4:
        st.metric("❌ Missed", f"{fn}")

    st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">FEATURE IMPORTANCE</div>', unsafe_allow_html=True)
        fi = metrics['feature_importance']
        fi_df = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())}).sort_values('Importance', ascending=True)
        fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale=[[0,'#1a0000'],[1,'#ff3333']])
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#888', height=350, showlegend=False, coloraxis_showscale=False,
            margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor='#1a1a1a'), yaxis=dict(gridcolor='#1a1a1a'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">ROC CURVE</div>', unsafe_allow_html=True)
        fpr, tpr, _ = metrics['roc_curve']
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
            name=f"AUC={metrics['roc_auc']}%", line=dict(color='#ff3333', width=2)))
        fig2.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
            name='Random', line=dict(color='#333', dash='dash')))
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#888', height=350, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(gridcolor='#1a1a1a', title='FPR'),
            yaxis=dict(gridcolor='#1a1a1a', title='TPR'),
            legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">CONFUSION MATRIX</div>', unsafe_allow_html=True)
    fig3 = px.imshow(cm,
        labels=dict(x="Predicted", y="Actual"),
        x=['Stay', 'Churn'], y=['Stay', 'Churn'],
        color_continuous_scale=[[0,'#0a0a0a'],[1,'#ff3333']],
        text_auto=True)
    fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#888', width=380, height=320,
        margin=dict(l=0,r=0,t=10,b=0), coloraxis_showscale=False)
    st.plotly_chart(fig3)

    st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">CUSTOMER PREDICTIONS</div>', unsafe_allow_html=True)
    result_df = predict_churn(model, df, df)

    filter_opt = st.radio("Filter:", ["All", "🔴 Will Churn", "🟢 Will Stay"], horizontal=True)
    if filter_opt == "🔴 Will Churn":
        display_df = result_df[result_df['Prediction'] == '🔴 Will Churn']
    elif filter_opt == "🟢 Will Stay":
        display_df = result_df[result_df['Prediction'] == '🟢 Will Stay']
    else:
        display_df = result_df

    st.dataframe(display_df.sort_values('Churn_Probability', ascending=False),
        use_container_width=True, height=350)

    csv = result_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Predictions CSV", csv, "churn_predictions.csv", "text/csv")

    st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">CHURN DISTRIBUTION</div>', unsafe_allow_html=True)
    churn_counts = df['Churn'].value_counts().reset_index()
    churn_counts.columns = ['Churn', 'Count']
    churn_counts['Churn'] = churn_counts['Churn'].map({0: 'Will Stay', 1: 'Will Churn'})
    fig4 = px.pie(churn_counts, values='Count', names='Churn', hole=0.5,
        color_discrete_map={'Will Stay': '#00ff88', 'Will Churn': '#ff3333'})
    fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#888', height=350,
        legend=dict(bgcolor='rgba(0,0,0,0)'))
    fig4.update_traces(textfont_color='white')
    st.plotly_chart(fig4, use_container_width=True)