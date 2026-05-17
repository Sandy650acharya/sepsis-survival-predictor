import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Sepsis Survival Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS FOR PREMIUM LOOK
# =============================================================================
st.markdown("""
<style>
    /* Main background and text */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a5f 0%, #2d5a8c 100%);
    }
    [data-testid="stSidebar"] .element-container {
        color: white;
    }
    [data-testid="stSidebar"] label {
        color: #e8eef5 !important;
        font-weight: 500;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #3b82f6;
        margin-bottom: 1rem;
    }
    
    .result-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
        margin: 1.5rem 0;
    }
    
    /* Risk level cards */
    .risk-low {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 5px solid #28a745;
    }
    .risk-moderate {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        border-left: 5px solid #ffc107;
    }
    .risk-high {
        background: linear-gradient(135deg, #ffe5d0 0%, #ffd4b8 100%);
        border-left: 5px solid #fd7e14;
    }
    .risk-critical {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 5px solid #dc3545;
    }
    
    /* Feature insight boxes */
    .feature-box {
        background: #f8f9fa;
        padding: 0.8rem 1.2rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        text-align: center;
        margin: 0.5rem 0;
    }
    .feature-label {
        font-size: 0.75rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }
    .feature-value {
        font-size: 1.4rem;
        font-weight: 600;
        color: #1e3a5f;
        margin: 0;
    }
    
    /* Headers */
    .section-header {
        color: #1e3a5f;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e9ecef;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.4);
    }
    
    /* Remove default padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Info box */
    .info-box {
        background: #e7f3ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Insight bullet points */
    .insight-item {
        background: white;
        padding: 0.8rem 1.2rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        border-left: 3px solid #3b82f6;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD MODEL ARTIFACTS
# =============================================================================
@st.cache_resource
def load_artifacts():
    try:
        with open("sepsis_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("features.json", "r") as f:
            features = json.load(f)
        with open("model_metadata.json", "r") as f:
            metadata = json.load(f)
        return model, scaler, features, metadata
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None, None

model, scaler, features, metadata = load_artifacts()

# =============================================================================
# SIDEBAR - INPUT SECTION
# =============================================================================
with st.sidebar:
    st.markdown("<h2 style='color: white; margin-bottom: 2rem;'>🏥 Patient Input</h2>", unsafe_allow_html=True)
    
    st.markdown("<h3 style='color: #e8eef5; font-size: 1.1rem; margin-top: 1.5rem;'>Demographics</h3>", unsafe_allow_html=True)
    age = st.slider("Age (years)", 0, 100, 65, help="Patient age in years")
    sex = st.selectbox("Sex", ["Male", "Female"])
    episode = st.number_input("Episode Number", 1, 10, 1, help="Sepsis episode count (1=first occurrence)")
    
    st.markdown("---")
    
    # Clinical indicators toggle
    st.markdown("<h3 style='color: #e8eef5; font-size: 1.1rem;'>Clinical Assessment</h3>", unsafe_allow_html=True)
    use_clinical = st.checkbox("Enable qSOFA Clinical Scoring", value=False, help="Include quick Sequential Organ Failure Assessment")
    
    if use_clinical:
        resp_rate = st.number_input("Respiratory Rate (breaths/min)", 8, 50, 18, help="Normal: 12-20")
        sbp = st.number_input("Systolic BP (mmHg)", 60, 200, 120, help="Normal: 90-120")
        mental_status = st.selectbox("Mental Status", ["Alert", "Confused"], help="Current consciousness level")
    
    st.markdown("---")
    
    # Predict button
    predict_button = st.button("🔬 Predict Survival", use_container_width=True)
    
    st.markdown("---")
    
    # Model info
    if metadata:
        st.markdown("<h3 style='color: #e8eef5; font-size: 0.9rem;'>Model Performance</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: #b8c5d6; font-size: 0.85rem;'>ROC-AUC: {metadata['auc']*100:.1f}%<br>Precision: {metadata['precision']*100:.1f}%<br>F1 Score: {metadata['f1']*100:.1f}%</p>", unsafe_allow_html=True)

# =============================================================================
# MAIN CONTENT AREA
# =============================================================================

# Header
st.markdown("<h1 style='color: #1e3a5f; margin-bottom: 0.5rem;'>Sepsis Survival Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #6c757d; font-size: 1.1rem; margin-bottom: 2rem;'>Clinical decision support for sepsis outcome prediction</p>", unsafe_allow_html=True)

# =============================================================================
# DERIVED FEATURES SECTION (Always visible)
# =============================================================================
st.markdown("<div class='section-header'>📊 Derived Features</div>", unsafe_allow_html=True)

# Calculate derived features
sex_encoded = 0 if sex == "Male" else 1
log_age = np.log1p(age)
age_x_episode = age * episode
episode_sq = episode ** 2
age_group = (
    "Child" if age < 18 else
    "Young Adult" if age < 40 else
    "Middle Age" if age < 60 else
    "Senior" if age < 75 else "Elderly"
)
is_elderly = age >= 65
is_repeat = episode > 1

# Display in grid
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Log(Age)</div>
        <div class='feature-value'>{log_age:.3f}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Age × Episode</div>
        <div class='feature-value'>{age_x_episode}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Episode²</div>
        <div class='feature-value'>{episode_sq}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Age Group</div>
        <div class='feature-value' style='font-size: 1.1rem;'>{age_group}</div>
    </div>
    """, unsafe_allow_html=True)

col5, col6, col7, col8 = st.columns(4)

with col5:
    elderly_icon = "✓" if is_elderly else "✗"
    elderly_color = "#28a745" if is_elderly else "#dc3545"
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Elderly (≥65)</div>
        <div class='feature-value' style='color: {elderly_color};'>{elderly_icon}</div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    repeat_icon = "✓" if is_repeat else "✗"
    repeat_color = "#dc3545" if is_repeat else "#28a745"
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Repeat Sepsis</div>
        <div class='feature-value' style='color: {repeat_color};'>{repeat_icon}</div>
    </div>
    """, unsafe_allow_html=True)

with col7:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Sex Code</div>
        <div class='feature-value'>{sex_encoded}</div>
    </div>
    """, unsafe_allow_html=True)

with col8:
    st.markdown(f"""
    <div class='feature-box'>
        <div class='feature-label'>Age Group Code</div>
        <div class='feature-value'>{0 if age < 18 else 1 if age < 40 else 2 if age < 60 else 3 if age < 75 else 4}</div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# PREDICTION SECTION
# =============================================================================

def engineer_features(age, sex, episode):
    return {
        "age_years": age,
        "sex_0male_1female": 0 if sex == "Male" else 1,
        "episode_number": episode,
        "log_age": np.log1p(age),
        "age_x_episode": age * episode,
        "episode_sq": episode ** 2,
        "age_group_code": (
            0 if age < 18 else 1 if age < 40 else 2 if age < 60 else 3 if age < 75 else 4
        ),
        "is_elderly": int(age >= 65),
        "is_repeat_sepsis": int(episode > 1)
    }

def calculate_qsofa(resp_rate, sbp, mental_status):
    score = 0
    criteria = []
    if resp_rate >= 22:
        score += 1
        criteria.append(f"Respiratory rate ≥22 ({resp_rate} breaths/min)")
    if sbp <= 100:
        score += 1
        criteria.append(f"Systolic BP ≤100 ({sbp} mmHg)")
    if mental_status == "Confused":
        score += 1
        criteria.append("Altered mental status")
    return score, criteria

def adjust_probability(p, qsofa):
    p = p / 100
    odds = p / (1 - p + 1e-6)
    multipliers = {0: 1.0, 1: 1.3, 2: 1.8, 3: 2.5}
    odds = odds / multipliers[qsofa]
    p = odds / (1 + odds)
    return p * 100

def get_risk_category(prob):
    if prob >= 75:
        return "Low Risk", "#28a745", "risk-low"
    elif prob >= 60:
        return "Moderate Risk", "#ffc107", "risk-moderate"
    elif prob >= 40:
        return "High Risk", "#fd7e14", "risk-high"
    else:
        return "Critical Risk", "#dc3545", "risk-critical"

if predict_button:
    if model is None:
        st.error("Model not loaded. Please check model files.")
    else:
        # Engineer features
        feature_dict = engineer_features(age, sex, episode)
        df = pd.DataFrame([feature_dict])
        df = df[features]
        
        # Scale and predict
        scaled = scaler.transform(df)
        proba = model.predict_proba(scaled)[0]
        ml_prob = proba[1] * 100
        
        # Clinical adjustment if enabled
        if use_clinical:
            qsofa_score, qsofa_criteria = calculate_qsofa(resp_rate, sbp, mental_status)
            final_prob = adjust_probability(ml_prob, qsofa_score)
        else:
            final_prob = ml_prob
            qsofa_score = None
            qsofa_criteria = []
        
        # Determine risk category
        risk_label, risk_color, risk_class = get_risk_category(final_prob)
        
        st.markdown("<div class='section-header'>🎯 Prediction Results</div>", unsafe_allow_html=True)
        
        # =================================================================
        # MAIN RESULT CARDS
        # =================================================================
        
        if use_clinical:
            # Three columns: ML, qSOFA, Final
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div class='result-card' style='text-align: center;'>
                    <div style='color: #6c757d; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem;'>ML Prediction</div>
                    <div style='font-size: 3rem; font-weight: 700; color: #3b82f6; margin: 1rem 0;'>{ml_prob:.1f}%</div>
                    <div style='color: #6c757d; font-size: 0.85rem;'>Survival Probability</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                qsofa_color = "#dc3545" if qsofa_score >= 2 else "#ffc107" if qsofa_score == 1 else "#28a745"
                st.markdown(f"""
                <div class='result-card' style='text-align: center;'>
                    <div style='color: #6c757d; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem;'>qSOFA Score</div>
                    <div style='font-size: 3rem; font-weight: 700; color: {qsofa_color}; margin: 1rem 0;'>{qsofa_score}/3</div>
                    <div style='color: #6c757d; font-size: 0.85rem;'>Clinical Severity</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class='result-card {risk_class}' style='text-align: center;'>
                    <div style='color: #495057; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem;'>Final Assessment</div>
                    <div style='font-size: 3rem; font-weight: 700; color: {risk_color}; margin: 1rem 0;'>{final_prob:.1f}%</div>
                    <div style='font-size: 1.2rem; font-weight: 600; color: {risk_color};'>{risk_label}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            # Single large card
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                <div class='result-card {risk_class}' style='text-align: center; padding: 3rem;'>
                    <div style='color: #495057; font-size: 1rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 1rem;'>Predicted Survival Probability</div>
                    <div style='font-size: 4.5rem; font-weight: 700; color: {risk_color}; margin: 1.5rem 0;'>{final_prob:.1f}%</div>
                    <div style='font-size: 1.5rem; font-weight: 600; color: {risk_color}; margin-top: 1rem;'>{risk_label}</div>
                </div>
                """, unsafe_allow_html=True)
        
        # =================================================================
        # RISK GAUGE VISUALIZATION
        # =================================================================
        
        st.markdown("<div class='section-header'>📈 Risk Assessment Gauge</div>", unsafe_allow_html=True)
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=final_prob,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Survival Probability", 'font': {'size': 24, 'color': '#1e3a5f'}},
            number={'suffix': "%", 'font': {'size': 48}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': "#1e3a5f"},
                'bar': {'color': risk_color, 'thickness': 0.75},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#dee2e6",
                'steps': [
                    {'range': [0, 40], 'color': '#f8d7da'},
                    {'range': [40, 60], 'color': '#ffe5d0'},
                    {'range': [60, 75], 'color': '#fff3cd'},
                    {'range': [75, 100], 'color': '#d4edda'}
                ],
                'threshold': {
                    'line': {'color': "#1e3a5f", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=60, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            font={'family': 'Arial, sans-serif'}
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # =================================================================
        # FEATURE IMPORTANCE & INSIGHTS
        # =================================================================
        
        st.markdown("<div class='section-header'>🔍 Risk Factor Analysis</div>", unsafe_allow_html=True)
        
        # Calculate feature impacts
        insights = []
        feature_impacts = {}
        
        # Age impact
        if age >= 75:
            insights.append(("Very advanced age (≥75 years) - significant mortality risk factor", "#dc3545", "high"))
            feature_impacts['Age'] = (age - 65) / 35 * 30  # Scale to percentage impact
        elif age >= 65:
            insights.append(("Advanced age (≥65 years) - increased mortality risk", "#fd7e14", "moderate"))
            feature_impacts['Age'] = (age - 65) / 35 * 20
        elif age < 18:
            insights.append(("Pediatric patient - specialized risk assessment needed", "#3b82f6", "info"))
            feature_impacts['Age'] = 10
        
        # Episode impact
        if episode > 2:
            insights.append((f"Multiple recurrent sepsis episodes ({episode}) - severe vulnerability", "#dc3545", "high"))
            feature_impacts['Episode'] = episode * 8
        elif episode > 1:
            insights.append(("Recurrent sepsis episode - increased vulnerability", "#fd7e14", "moderate"))
            feature_impacts['Episode'] = 12
        
        # Clinical insights if enabled
        if use_clinical:
            for criterion in qsofa_criteria:
                insights.append((criterion, "#fd7e14", "clinical"))
                
            if qsofa_score >= 2:
                insights.append(("qSOFA score ≥2 indicates high risk of organ dysfunction", "#dc3545", "high"))
                feature_impacts['qSOFA'] = qsofa_score * 15
            elif qsofa_score == 1:
                insights.append(("qSOFA score of 1 - monitor closely", "#ffc107", "moderate"))
                feature_impacts['qSOFA'] = 8
        
        # Display insights
        if insights:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                for insight, color, severity in insights:
                    icon = "⚠️" if severity == "high" else "⚡" if severity == "moderate" else "ℹ️"
                    st.markdown(f"""
                    <div class='insight-item' style='border-left-color: {color};'>
                        <span style='font-size: 1.1rem; margin-right: 0.5rem;'>{icon}</span>
                        <span style='color: #2c3e50;'>{insight}</span>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                # Feature impact chart
                if feature_impacts:
                    fig_impact = go.Figure(go.Bar(
                        y=list(feature_impacts.keys()),
                        x=list(feature_impacts.values()),
                        orientation='h',
                        marker=dict(
                            color=list(feature_impacts.values()),
                            colorscale='RdYlGn_r',
                            showscale=False
                        ),
                        text=[f"{v:.0f}%" for v in feature_impacts.values()],
                        textposition='outside'
                    ))
                    
                    fig_impact.update_layout(
                        title="Feature Impact on Risk",
                        title_font=dict(size=14, color='#1e3a5f'),
                        xaxis_title="Impact (%)",
                        height=len(feature_impacts) * 60 + 100,
                        margin=dict(l=10, r=10, t=40, b=10),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        xaxis=dict(showgrid=True, gridcolor='#e9ecef')
                    )
                    
                    st.plotly_chart(fig_impact, use_container_width=True)
        else:
            st.markdown("""
            <div class='info-box'>
                <strong>✓ No significant risk factors detected</strong><br>
                Patient profile shows favorable indicators for survival outcome.
            </div>
            """, unsafe_allow_html=True)
        
        # =================================================================
        # COMPARISON VISUALIZATION (if clinical enabled)
        # =================================================================
        
        if use_clinical and abs(ml_prob - final_prob) > 1:
            st.markdown("<div class='section-header'>⚖️ ML vs Clinical Assessment</div>", unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Comparison bar chart
                fig_compare = go.Figure()
                
                fig_compare.add_trace(go.Bar(
                    name='ML Prediction',
                    x=['Survival Probability'],
                    y=[ml_prob],
                    marker_color='#3b82f6',
                    text=[f'{ml_prob:.1f}%'],
                    textposition='outside'
                ))
                
                fig_compare.add_trace(go.Bar(
                    name='Clinical Adjusted',
                    x=['Survival Probability'],
                    y=[final_prob],
                    marker_color=risk_color,
                    text=[f'{final_prob:.1f}%'],
                    textposition='outside'
                ))
                
                fig_compare.update_layout(
                    title='Probability Comparison',
                    yaxis_title='Survival %',
                    height=350,
                    barmode='group',
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    yaxis=dict(range=[0, 105], showgrid=True, gridcolor='#e9ecef')
                )
                
                st.plotly_chart(fig_compare, use_container_width=True)
            
            with col2:
                # Adjustment explanation
                adjustment = final_prob - ml_prob
                adjustment_text = "decreased" if adjustment < 0 else "increased"
                
                st.markdown(f"""
                <div class='result-card' style='height: 280px; display: flex; flex-direction: column; justify-content: center;'>
                    <h4 style='color: #1e3a5f; margin-bottom: 1rem;'>Clinical Impact</h4>
                    <p style='font-size: 1.1rem; color: #495057; line-height: 1.6;'>
                        The qSOFA clinical assessment <strong>{adjustment_text}</strong> the survival probability by 
                        <strong style='color: {risk_color};'>{abs(adjustment):.1f}%</strong>
                    </p>
                    <p style='color: #6c757d; margin-top: 1rem; font-size: 0.95rem;'>
                        This adjustment reflects the patient's current physiological status beyond demographic factors.
                    </p>
                </div>
                """, unsafe_allow_html=True)
        
        # =================================================================
        # CLINICAL RECOMMENDATION
        # =================================================================
        
        st.markdown("<div class='section-header'>💊 Clinical Recommendation</div>", unsafe_allow_html=True)
        
        if final_prob >= 75:
            recommendation = """
            <div class='info-box' style='border-left-color: #28a745; background: #d4edda;'>
                <h4 style='color: #155724; margin-top: 0;'>✓ Low Risk - Standard Care Protocol</h4>
                <ul style='color: #155724; margin-bottom: 0;'>
                    <li>Continue routine monitoring and supportive care</li>
                    <li>Regular vital signs assessment per facility protocol</li>
                    <li>Standard antibiotic therapy as indicated</li>
                    <li>Patient education on warning signs</li>
                </ul>
            </div>
            """
        elif final_prob >= 60:
            recommendation = """
            <div class='info-box' style='border-left-color: #ffc107; background: #fff3cd;'>
                <h4 style='color: #856404; margin-top: 0;'>⚡ Moderate Risk - Enhanced Monitoring</h4>
                <ul style='color: #856404; margin-bottom: 0;'>
                    <li>Increase monitoring frequency (q2-4h vitals)</li>
                    <li>Consider early goal-directed therapy</li>
                    <li>Prepare for potential ICU transfer if deterioration</li>
                    <li>Ensure adequate IV access and fluid management</li>
                </ul>
            </div>
            """
        elif final_prob >= 40:
            recommendation = """
            <div class='info-box' style='border-left-color: #fd7e14; background: #ffe5d0;'>
                <h4 style='color: #8a4419; margin-top: 0;'>⚠️ High Risk - Intensive Care Required</h4>
                <ul style='color: #8a4419; margin-bottom: 0;'>
                    <li>Immediate ICU consultation recommended</li>
                    <li>Continuous vital signs monitoring</li>
                    <li>Aggressive fluid resuscitation and vasopressor support</li>
                    <li>Serial lactate measurements and organ function assessment</li>
                    <li>Consider advanced life support readiness</li>
                </ul>
            </div>
            """
        else:
            recommendation = """
            <div class='info-box' style='border-left-color: #dc3545; background: #f8d7da;'>
                <h4 style='color: #721c24; margin-top: 0;'>🚨 Critical Risk - URGENT Intervention</h4>
                <ul style='color: #721c24; margin-bottom: 0;'>
                    <li><strong>IMMEDIATE ICU transfer required</strong></li>
                    <li>Activate rapid response/code team as needed</li>
                    <li>Initiate aggressive hemodynamic support</li>
                    <li>Consider mechanical ventilation readiness</li>
                    <li>Family counseling and goals of care discussion</li>
                    <li>Multidisciplinary team consultation (ID, critical care)</li>
                </ul>
            </div>
            """
        
        st.markdown(recommendation, unsafe_allow_html=True)
        
        # Disclaimer
        st.markdown("""
        <div style='background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-top: 2rem; border: 1px dashed #dee2e6;'>
            <p style='color: #6c757d; font-size: 0.85rem; margin: 0; text-align: center;'>
                <strong>⚕️ Clinical Decision Support Tool</strong><br>
                This prediction is for educational and decision support purposes only. 
                Always integrate with comprehensive clinical assessment and judgment. 
                Not a substitute for professional medical evaluation.
            </p>
        </div>
        """, unsafe_allow_html=True)

else:
    # Welcome message when no prediction yet
    st.markdown("""
    <div class='result-card' style='text-align: center; padding: 3rem;'>
        <h3 style='color: #1e3a5f; margin-bottom: 1rem;'>Welcome to Sepsis Survival Predictor</h3>
        <p style='color: #6c757d; font-size: 1.1rem; line-height: 1.6;'>
            Enter patient demographics in the sidebar and click <strong>"Predict Survival"</strong> 
            to generate Survival probability assessment.
        </p>
        <p style='color: #6c757d; font-size: 0.95rem; margin-top: 1.5rem;'>
            Enable <strong>qSOFA Clinical Scoring</strong> for enhanced risk stratification based on physiological parameters.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show example
    st.markdown("<div class='section-header'>📋 How It Works</div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #3b82f6; margin-top: 0;'>1️⃣ Input Data</h4>
            <p style='color: #6c757d; font-size: 0.9rem;'>
                Enter patient age, sex, and sepsis episode number. Optionally enable clinical indicators.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #3b82f6; margin-top: 0;'>2️⃣ Analysis</h4>
            <p style='color: #6c757d; font-size: 0.9rem;'>
                Machine learning model analyzes patterns from 110,000+ sepsis cases to predict survival.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #3b82f6; margin-top: 0;'>3️⃣ Get Results</h4>
            <p style='color: #6c757d; font-size: 0.9rem;'>
                Receive survival probability, risk category, feature insights, and clinical recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)