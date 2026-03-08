import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt

# Set page config for a premium look
st.set_page_config(
    page_title="Hepatitis AI Diagnostics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a jaw-dropping premium UI
st.markdown("""
<style>
    /* Dark Premium Theme Settings */
    [data-testid="stAppViewContainer"] {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .main-header {
        font-size: 56px;
        background: -webkit-linear-gradient(45deg, #38BDF8, #818CF8, #C084FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        text-align: center;
        letter-spacing: -1px;
        margin-bottom: 20px;
        padding-top: 20px;
        animation: fadeIn 1.5s ease-in-out;
    }

    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(-20px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    .sub-title {
        text-align: center;
        font-size: 18px;
        color: #94A3B8;
        font-weight: 300;
        margin-bottom: 40px;
    }

    .section-header {
        font-size: 24px;
        color: #E2E8F0;
        font-weight: 700;
        margin-top: 30px;
        margin-bottom: 20px;
        border-bottom: 2px solid #334155;
        padding-bottom: 15px;
        display: flex;
        align-items: center;
    }

    .section-header::before {
        content: "";
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: linear-gradient(135deg, #38BDF8, #818CF8);
        margin-right: 12px;
    }

    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -2px rgba(0, 0, 0, 0.15);
        border-color: #475569;
    }

    .metric-title {
        color: #94A3B8;
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-value {
        color: #F8FAFC;
        font-size: 36px;
        font-weight: 800;
        margin-top: 10px;
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #3B82F6 0%, #8B5CF6 100%);
        color: white;
        border: none;
        padding: 16px 24px;
        border-radius: 12px;
        font-size: 20px;
        font-weight: 700;
        width: 100%;
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.3), 0 4px 6px -2px rgba(59, 130, 246, 0.1);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    div[data-testid="stButton"] button:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 20px 25px -5px rgba(59, 130, 246, 0.4), 0 10px 10px -5px rgba(59, 130, 246, 0.2);
        color: white;
        border: none;
    }
    
    /* DataFrame Styling */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #334155;
    }
    
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
        padding-bottom: 5px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding: 5px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 18px;
    }

    .stTabs [aria-selected="true"] {
        color: #38BDF8 !important;
        background-color: transparent !important;
    }

    /* Warning/Success Boxes */
    .result-box-safe {
        background: linear-gradient(135deg, #064E3B, #065F46);
        border: 1px solid #10B981;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.2);
    }
    .result-box-danger {
        background: linear-gradient(135deg, #7F1D1D, #991B1B);
        border: 1px solid #EF4444;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.3);
    }
    .result-text {
        font-size: 28px;
        font-weight: 800;
        color: white;
        margin-bottom: 10px;
    }
    .result-sub {
        font-size: 18px;
        color: rgba(255, 255, 255, 0.8);
    }
</style>
""", unsafe_allow_html=True)

# Function to load model safely
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'hepatitis_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

@st.cache_data
def load_data():
    df_path = os.path.join(os.path.dirname(__file__), 'hepatitis_deployment_dataset.csv')
    if os.path.exists(df_path):
        return pd.read_csv(df_path)
    return pd.DataFrame()

model = load_model()
df = load_data()

# Header
st.markdown('<div class="main-header">Hepatitis AI Diagnostics Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced Machine Learning for Clinical Hepatology Analysis</div>', unsafe_allow_html=True)

if model is None:
    st.error("⚠️ Model file not found. System offline.")
    st.stop()
if df.empty:
    st.error("⚠️ Dataset not found. Interactive visualizations offline.")
    st.stop()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔬 Diagnostic Prediction Center", "📊 Advanced Data Explorer", "📈 Correlation Matrix Engine", "🌍 Global Insight Dashboard"])

with tab1:
    st.markdown('<div class="section-header">Patient Clinical Profile</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1.2, 1.2, 1])
    
    with col1:
        st.markdown("**Demographics**")
        age = st.slider("Patient Age", min_value=1, max_value=100, value=40, help="Age in years")
        sex_input = st.radio("Biological Sex", options=["Male", "Female"], horizontal=True)
        sex = 0 if sex_input == "Male" else 1 
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Panel 1: Core Liver Enzymes**")
        alt = st.number_input("ALT (Alanine Transaminase)", min_value=0.0, max_value=500.0, value=25.0, format="%.2f")
        ast = st.number_input("AST (Aspartate Transaminase)", min_value=0.0, max_value=500.0, value=25.0, format="%.2f")
        alp = st.number_input("ALP (Alkaline Phosphatase)", min_value=0.0, max_value=500.0, value=70.0, format="%.2f")
        
    with col2:
        st.markdown("**Panel 2: Synthesis & Clearance**")
        alb = st.number_input("ALB (Albumin)", min_value=0.0, max_value=100.0, value=40.0, format="%.2f")
        bil = st.number_input("BIL (Bilirubin)", min_value=0.0, max_value=100.0, value=10.0, format="%.2f")
        col_che, col_chol = st.columns(2)
        with col_che:
            che = st.number_input("CHE (Cholinesterase)", min_value=0.0, max_value=50.0, value=8.0, format="%.2f")
        with col_chol:
            chol = st.number_input("CHOL (Cholesterol)", min_value=0.0, value=5.0, format="%.2f")
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Panel 3: Ancillary Metrics**")
        col_crea, col_ggt = st.columns(2)
        with col_crea:
            crea = st.number_input("CREA (Creatinine)", min_value=0.0, max_value=1500.0, value=80.0, format="%.2f")
        with col_ggt:
            ggt = st.number_input("GGT", min_value=0.0, max_value=1000.0, value=25.0, format="%.2f")
            
        prot = st.number_input("PROT (Total Protein)", min_value=0.0, max_value=150.0, value=70.0, format="%.2f")

    with col3:
        st.markdown("**Derived Biological Markers**")
        st.caption("AI dynamically updates these markers.")
        
        def_ast_alt = ast / alt if alt > 0 else 0.0
        def_bil_alb = bil / alb if alb > 0 else 0.0
        def_liver_idx = np.sqrt(ast * alt) if ast*alt > 0 else 0.0
        def_prot_bal = prot - alb
        def_chol_crea = chol / crea if crea > 0 else 0.0

        ast_alt_ratio = st.number_input("AST/ALT Ratio", value=float(def_ast_alt), format="%.4f")
        bil_alb_ratio = st.number_input("BIL/ALB Ratio", value=float(def_bil_alb), format="%.4f")
        liver_enzyme_index = st.number_input("Liver Enzyme Index", value=float(def_liver_idx), format="%.4f")
        protein_balance = st.number_input("Protein Balance", value=float(def_prot_bal), format="%.4f")
        chol_crea_ratio = st.number_input("CHOL/CREA Ratio", value=float(def_chol_crea), format="%.4f")
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        predict_btn = st.button("🚀 INITIALIZE SCAN", use_container_width=True)

    if predict_btn:
        st.markdown("---")
        st.markdown('<div class="section-header">Diagnostic Output</div>', unsafe_allow_html=True)
        
        input_data = {
            "Age": age, "Sex": sex, "ALB": alb, "ALP": alp, "ALT": alt, 
            "AST": ast, "BIL": bil, "CHE": che, "CHOL": chol, "CREA": crea, 
            "GGT": ggt, "PROT": prot, "AST_ALT_ratio": ast_alt_ratio, 
            "BIL_ALB_ratio": bil_alb_ratio, "liver_enzyme_index": liver_enzyme_index, 
            "protein_balance": protein_balance, "chol_crea_ratio": chol_crea_ratio
        }
        
        input_df = pd.DataFrame([input_data])
        
        with st.spinner("Executing Neural Analytics Engine..."):
            import time
            time.sleep(1) # Add slight suspense for dramatic effect
            
            pred = model.predict(input_df)[0]
            proba = model.predict_proba(input_df)[0]
            
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                if pred == 0:
                    st.markdown(f'''
                    <div class="result-box-safe">
                        <div class="result-text">🧬 STATUS: NEGATIVE</div>
                        <div class="result-sub">No acute markers for Hepatitis detected.</div>
                    </div>
                    ''', unsafe_allow_html=True)
                    st.balloons()
                else:
                    st.markdown(f'''
                    <div class="result-box-danger">
                        <div class="result-text">⚠️ STATUS: POSITIVE / AT RISK</div>
                        <div class="result-sub">Anomalous markers flag potential Hepatitis risk.</div>
                    </div>
                    ''', unsafe_allow_html=True)
            
            with res_col2:
                # Plotly Gauge for probability
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = proba[1] * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Disease Probability Risk", 'font': {'size': 24, 'color': '#E2E8F0'}},
                    number = {'suffix': "%", 'font': {'size': 40, 'color': '#F8FAFC'}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#EF4444" if pred == 1 else "#10B981"},
                        'bgcolor': "#1E293B",
                        'borderwidth': 2,
                        'bordercolor': "#334155",
                        'steps': [
                            {'range': [0, 30], 'color': '#064E3B'},
                            {'range': [30, 60], 'color': '#D97706'},
                            {'range': [60, 100], 'color': '#7F1D1D'}
                        ],
                    }
                ))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#F8FAFC"}, margin=dict(t=50, b=0, l=0, r=0), height=250)
                st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown('<div class="section-header">Dataset Overview Engine</div>', unsafe_allow_html=True)
    st.markdown("Instantly inspect raw clinical data directly from the system's memory.")
    
    # Dataset Preview 
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'''<div class="metric-card"><div class="metric-title">Total Records</div><div class="metric-value">{df.shape[0]}</div></div>''', unsafe_allow_html=True)
    c2.markdown(f'''<div class="metric-card"><div class="metric-title">Clinical Features</div><div class="metric-value">{df.shape[1] - 1}</div></div>''', unsafe_allow_html=True)
    c3.markdown(f'''<div class="metric-card"><div class="metric-title">Missing Values</div><div class="metric-value">{df.isnull().sum().sum()}</div></div>''', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Live Data Feed (df.head)**")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.markdown("---")
    st.markdown('<div class="section-header">Dynamic Visual Inspector</div>', unsafe_allow_html=True)
    st.write("Construct real-time visual configurations. Select attributes to instantly render Plotly-powered graphics.")
    
    viz_col1, viz_col2, viz_col3 = st.columns([1, 1, 2])
    all_columns = df.columns.tolist()
    
    with viz_col1:
        x_axis = st.selectbox("X-Axis Feature", all_columns, index=all_columns.index('Age'))
    with viz_col2:
        y_axis = st.selectbox("Y-Axis Feature", all_columns, index=all_columns.index('AST') if 'AST' in all_columns else 0)
    with viz_col3:
        chart_type = st.selectbox("Visualization Engine", ["Interactive Scatter Plot", "Feature Distribution (Histogram)", "Box Plot (Summary)"])
        
    if chart_type == "Interactive Scatter Plot":
        fig = px.scatter(df, x=x_axis, y=y_axis, color="Category", 
                         title=f"{y_axis} vs {x_axis} by Category",
                         color_continuous_scale=px.colors.sequential.Agsunset,
                         template="plotly_dark", opacity=0.8)
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
        st.plotly_chart(fig, use_container_width=True)
        
    elif chart_type == "Feature Distribution (Histogram)":
        fig = px.histogram(df, x=x_axis, color="Category", barmode="overlay", 
                           title=f"Distribution map of {x_axis}", 
                           template="plotly_dark", opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        fig = px.box(df, x="Category", y=y_axis, color="Category",
                     title=f"Distribution of {y_axis} grouped by Event Category", 
                     template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.markdown('<div class="section-header">Global Correlation Matrix</div>', unsafe_allow_html=True)
    st.write("Understand feature interdependencies at a macro scale using a high-density heatmap.")
    
    if st.button("Generate Hi-Res Correlation Map", type="primary"):
        with st.spinner("Computing relationships..."):
            numeric_df = df.select_dtypes(include=[np.number])
            corr = numeric_df.corr()
            
            fig = px.imshow(corr, text_auto=".1f", aspect="auto",
                            color_continuous_scale="RdBu_r", 
                            title="Interactive Feature Correlation Heatmap",
                            template="plotly_dark")
            fig.update_layout(height=800, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("💡 **Insight Engine:** Deep reds indicate high positive correlation, deep blues indicate high negative correlation. Diagonal represents perfect self-correlation.")

with tab4:
    st.markdown('<div class="section-header">Global Macro-Level Dataset Dashboard</div>', unsafe_allow_html=True)
    st.write("A comprehensive bird's-eye view of the entire clinical dataset, rendered for executive oversight.")
    
    # KPIs 
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    avg_age = df['Age'].mean() if 'Age' in df.columns else 0
    pos_cases = df[df['Category'] == 1].shape[0] if 'Category' in df.columns else 0
    neg_cases = df[df['Category'] == 0].shape[0] if 'Category' in df.columns else 0
    total = len(df)
    
    kpi_col1.markdown(f'''<div class="metric-card" style="padding: 10px;"><div class="metric-title">Total Patients</div><div class="metric-value">{total}</div></div>''', unsafe_allow_html=True)
    kpi_col2.markdown(f'''<div class="metric-card" style="padding: 10px;"><div class="metric-title">Avg Age</div><div class="metric-value">{avg_age:.1f}</div></div>''', unsafe_allow_html=True)
    kpi_col3.markdown(f'''<div class="metric-card" style="padding: 10px; border-left: 4px solid #10B981;"><div class="metric-title">Negative Cases</div><div class="metric-value" style="color: #10B981;">{neg_cases}</div></div>''', unsafe_allow_html=True)
    kpi_col4.markdown(f'''<div class="metric-card" style="padding: 10px; border-left: 4px solid #EF4444;"><div class="metric-title">Positive Cases</div><div class="metric-value" style="color: #EF4444;">{pos_cases}</div></div>''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    row1_col1, row1_col2 = st.columns(2)
    
    with row1_col1:
        if "Age" in df.columns and "Category" in df.columns:
            fig1 = px.histogram(df, x="Age", color="Category", nbins=30,
                                title="Demographic Age Distribution by Diagnosis",
                                color_discrete_sequence=["#10B981", "#EF4444"],
                                template="plotly_dark", opacity=0.85)
            st.plotly_chart(fig1, use_container_width=True)
        
    with row1_col2:
        if "Category" in df.columns:
            fig2 = px.pie(df, names="Category", title="Dataset Class Balance", 
                          color="Category", color_discrete_map={0: "#10B981", 1: "#EF4444"},
                          hole=0.4, template="plotly_dark")
            fig2.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig2, use_container_width=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        if 'AST' in df.columns and 'ALT' in df.columns and 'Category' in df.columns:
            fig3 = px.scatter(df, x="AST", y="ALT", color="Category",
                              size="Age" if "Age" in df.columns else None,
                              title="AST vs ALT Relationship Analysis",
                              color_discrete_sequence=["#10B981", "#EF4444"],
                              template="plotly_dark")
            st.plotly_chart(fig3, use_container_width=True)
            
    with row2_col2:
        if 'ALB' in df.columns and 'PROT' in df.columns and 'Category' in df.columns:
            fig4 = px.scatter(df, x="ALB", y="PROT", color="Category",
                              title="Albumin vs Total Protein Variance",
                              color_discrete_sequence=["#10B981", "#EF4444"],
                              template="plotly_dark")
            st.plotly_chart(fig4, use_container_width=True)

# Footer
st.markdown("""
<div style="text-align: center; margin-top: 50px; color: #64748B; font-size: 14px;">
    System constructed using <b>Streamlit</b> + <b>Plotly Engine</b>. Powered By Next-Gen Insights.
</div>
""", unsafe_allow_html=True)
