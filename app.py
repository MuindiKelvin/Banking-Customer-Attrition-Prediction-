import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from io import BytesIO

# Setting up page configuration
st.set_page_config(page_title="Bank Customer Attrition Predictor", layout="wide", initial_sidebar_state="expanded", page_icon="🏦")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main { background-color: #f5f7fa; }
    .stButton>button { 
        background-color: #0066cc; 
        color: white; 
        border-radius: 8px; 
        font-weight: bold;
        padding: 12px 20px;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #004d99;
        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
    }
    .stAlert { 
        border-radius: 8px; 
        border-left-width: 10px !important;
    }
    .stSpinner { margin: auto; }
    .risk-text { font-size: 28px; font-weight: bold; }
    .section-header {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 8px;
        margin-bottom: 10px;
        border-left: 5px solid #0066cc;
    }
    .small-font {
        font-size: 14px;
    }
    .info-box {
        background-color: #e6f3ff;
        padding: 10px;
        border-radius: 8px;
        margin: 10px 0;
        border: 1px solid #cce5ff;
    }
    </style>
""", unsafe_allow_html=True)

# Title and introduction
st.title("🏦 Bank Customer Attrition Predictor")
with st.expander("ℹ️ About this tool", expanded=True):
    st.markdown("""
    Welcome to the **Bank Customer Attrition Predictor**! This tool helps you identify customers at risk of leaving the bank and provides actionable recommendations to retain them.
    
    **How to use:**
    1. 📝 **Enter Customer Details** - Fill in the form with customer information
    2. 🔍 **Predict Risk** - Click the "Predict Attrition Risk" button
    3. 📊 **Review Insights** - See risk score, segment, and personalized recommendations
    
    **Tip:** Use the "Load Sample Data" button to try it with example data!
    """)

# Loading model and preprocessor
@st.cache_resource
def load_model_and_preprocessor():
    try:
        model = joblib.load('best_model.pkl')
        preprocessor = joblib.load('preprocessor.pkl')
        return model, preprocessor
    except FileNotFoundError:
        st.error("⚠️ Model or preprocessor files are missing. Please ensure 'best_model.pkl' and 'preprocessor.pkl' are in the same directory.")
        return None, None

model, preprocessor = load_model_and_preprocessor()

# Defining feature lists
numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

# Defining possible values for categorical features
categorical_options = {
    'job': ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'],
    'marital': ['divorced', 'married', 'single'],
    'education': ['primary', 'secondary', 'tertiary', 'unknown'],
    'default': ['no', 'yes'],
    'housing': ['no', 'yes'],
    'loan': ['no', 'yes'],
    'contact': ['cellular', 'telephone', 'unknown'],
    'month': ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'],
    'poutcome': ['failure', 'other', 'success', 'unknown']
}

# Sidebar with instructions and feature importance
with st.sidebar:
    st.header("🧭 Navigation")
    
    st.markdown("**📚 How to Use**")
    st.markdown("""
    1. Complete all fields in the form
    2. Use sliders for numbers and dropdowns for categories
    3. Click **Predict Attrition Risk** button
    4. Review results and recommendations
    5. Download report for your records
    
    **💡 Tip**: Try the **Load Sample Data** button to see an example!
    """)
    
    # Placeholder for feature importance in sidebar
    st.markdown("### 📊 Key Factors")
    feature_importance_placeholder = st.empty()
    
    st.markdown("---")
    st.markdown("### 🛠️ Tool Information")
    st.markdown("""
    - Version: 1.0.0
    - Last Updated: May 2025
    - Contact: P2850809@my365.dmu.ac.uk
    """)

# Sample data function
def load_sample_data():
    return {
        'age': 35,
        'job': 'management',
        'marital': 'married',
        'education': 'tertiary',
        'default': 'no',
        'balance': 1500,
        'housing': 'yes',
        'loan': 'no',
        'contact': 'cellular',
        'day': 15,
        'month': 'may',
        'duration': 250,
        'campaign': 2,
        'pdays': -1,
        'previous': 0,
        'poutcome': 'unknown'
    }

# Input form
st.markdown('<div class="section-header"><h2>📝 Enter Customer Details</h2></div>', unsafe_allow_html=True)

# Sample data button outside form
col1, col2 = st.columns([1, 3])
with col1:
    if st.button("📋 Load Sample Data"):
        sample_data = load_sample_data()
        st.session_state.update(sample_data)
        st.success("✅ Sample data loaded successfully!")

with st.form("customer_form"):
    tabs = st.tabs(["👤 Demographics", "💰 Financial", "📞 Contact & Campaign"])
    
    with tabs[0]:
        st.markdown("### 👤 Demographic Information")
        col1, col2 = st.columns(2)
        with col1:
            age = st.slider("🧓 Age", min_value=18, max_value=100, value=st.session_state.get('age', 30), help="Customer's age")
            job = st.selectbox("💼 Job", options=categorical_options['job'], index=categorical_options['job'].index(st.session_state.get('job', 'management')), help="Customer's occupation")
        with col2:
            marital = st.selectbox("💍 Marital Status", options=categorical_options['marital'], index=categorical_options['marital'].index(st.session_state.get('marital', 'married')), help="Customer's marital status")
            education = st.selectbox("🎓 Education", options=categorical_options['education'], index=categorical_options['education'].index(st.session_state.get('education', 'tertiary')), help="Customer's education level")
        
        default = st.selectbox("⚠️ Credit Default", options=categorical_options['default'], index=categorical_options['default'].index(st.session_state.get('default', 'no')), help="Has credit in default?")

    with tabs[1]:
        st.markdown("### 💰 Financial Information")
        col3, col4 = st.columns(2)
        with col3:
            balance = st.slider("💵 Account Balance (€)", min_value=-10000, max_value=100000, value=st.session_state.get('balance', 1000), step=100, help="Customer's average yearly balance")
        with col4:
            housing = st.selectbox("🏠 Housing Loan", options=categorical_options['housing'], index=categorical_options['housing'].index(st.session_state.get('housing', 'yes')), help="Has a housing loan?")
            loan = st.selectbox("💳 Personal Loan", options=categorical_options['loan'], index=categorical_options['loan'].index(st.session_state.get('loan', 'no')), help="Has a personal loan?")

    with tabs[2]:
        st.markdown("### 📞 Contact & Campaign Information")
        col5, col6 = st.columns(2)
        with col5:
            contact = st.selectbox("📱 Contact Method", options=categorical_options['contact'], index=categorical_options['contact'].index(st.session_state.get('contact', 'cellular')), help="How was the customer contacted?")
            day = st.slider("📅 Day of Month", min_value=1, max_value=31, value=st.session_state.get('day', 15), help="Day of the last contact")
            month = st.selectbox("📆 Month", options=categorical_options['month'], index=categorical_options['month'].index(st.session_state.get('month', 'may')), help="Month of the last contact")
        with col6:
            duration = st.slider("⏱️ Last Contact Duration (seconds)", min_value=0, max_value=5000, value=st.session_state.get('duration', 300), step=10, help="Duration of the last contact")
            campaign = st.slider("📊 Number of Contacts", min_value=1, max_value=50, value=st.session_state.get('campaign', 1), help="Contacts performed in this campaign")
        
        col7, col8 = st.columns(2)
        with col7:
            pdays = st.slider("🗓️ Days Since Last Contact", min_value=-1, max_value=1000, value=st.session_state.get('pdays', -1), help="-1 means no previous contact")
        with col8:
            previous = st.slider("📝 Previous Contacts", min_value=0, max_value=50, value=st.session_state.get('previous', 0), help="Contacts before this campaign")
        
        poutcome = st.selectbox("🏆 Previous Outcome", options=categorical_options['poutcome'], index=categorical_options['poutcome'].index(st.session_state.get('poutcome', 'unknown')), help="Outcome of previous campaign")

    # Submit button
    st.markdown("### 🔍 Get Prediction")
    submitted = st.form_submit_button("🔮 Predict Attrition Risk", help="Click to predict the customer's attrition risk")

# Processing prediction
if submitted and model is not None and preprocessor is not None:
    # Input validation
    if duration < 0:
        st.error("⚠️ Last Contact Duration cannot be negative. Please adjust the value.")
    elif balance < -10000:
        st.error("⚠️ Account Balance cannot be less than -10,000. Please adjust the value.")
    else:
        with st.spinner("🔄 Calculating attrition risk..."):
            # Creating input dataframe
            input_data = pd.DataFrame({
                'age': [age],
                'job': [job],
                'marital': [marital],
                'education': [education],
                'default': [default],
                'balance': [balance],
                'housing': [housing],
                'loan': [loan],
                'contact': [contact],
                'day': [day],
                'month': [month],
                'duration': [duration],
                'campaign': [campaign],
                'pdays': [pdays],
                'previous': [previous],
                'poutcome': [poutcome]
            })

            try:
                # Preprocessing and predicting
                input_preprocessed = preprocessor.transform(input_data)
                risk_score = model.predict_proba(input_preprocessed)[0, 1]

                # Determining risk segment
                if risk_score <= 0.25:
                    risk_segment = "Low"
                    color = "green"
                    icon = "✅"
                    alert_type = st.success
                elif risk_score <= 0.5:
                    risk_segment = "Medium-Low"
                    color = "#FFC107"
                    icon = "⚠️"
                    alert_type = st.warning
                elif risk_score <= 0.75:
                    risk_segment = "Medium-High"
                    color = "orange"
                    icon = "🔔"
                    alert_type = st.warning
                else:
                    risk_segment = "High"
                    color = "red"
                    icon = "🚨"
                    alert_type = st.error

                # Displaying results
                st.markdown('<div class="section-header"><h2>📊 Prediction Results</h2></div>', unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**{icon} Attrition Risk Score**: <span style='color:{color}' class='risk-text'>{risk_score:.1%}</span>", unsafe_allow_html=True)
                with col2:
                    st.markdown(f"**{icon} Risk Segment**: <span style='color:{color}' class='risk-text'>{risk_segment}</span>", unsafe_allow_html=True)
                
                alert_type(f"{icon} This customer is in the {risk_segment} risk segment for attrition.")

                # Getting Customer profile summary
                st.markdown("### 👤 Customer Profile Summary")
                profile_col1, profile_col2, profile_col3 = st.columns(3)
                with profile_col1:
                    st.markdown(f"**Demographics**\n- 🧓 Age: {age}\n- 💼 Job: {job}\n- 💍 Marital: {marital}\n- 🎓 Education: {education}")
                with profile_col2:
                    st.markdown(f"**Financial**\n- 💵 Balance: €{balance}\n- 🏠 Housing: {housing}\n- 💳 Loan: {loan}\n- ⚠️ Default: {default}")
                with profile_col3:
                    st.markdown(f"**Campaign**\n- 📱 Contact: {contact}\n- 📆 Last Contact: {month} {day}\n- 📊 Contacts: {campaign}\n- 🏆 Previous: {poutcome}")

                # Providing Recommendations
                st.markdown("### 💡 Actionable Recommendations")
                recommendations = {
                    "High": {
                        "text": "High risk of churn. Immediate action required.",
                        "actions": [
                            "🎁 Offer personalized incentives (fee waivers, premium services)",
                            "📞 Schedule immediate outreach by retention team",
                            "📈 Conduct detailed account review to identify pain points",
                            "💯 Provide exclusive loyalty bonus to encourage retention"
                        ]
                    },
                    "Medium-High": {
                        "text": "Moderate to high risk. Active intervention needed.",
                        "actions": [
                            "🔍 Engage with targeted loyalty programs",
                            "📋 Conduct satisfaction survey to identify pain points",
                            "📱 Increase communication frequency with valuable updates",
                            "🤝 Offer relationship manager for personalized service"
                        ]
                    },
                    "Medium-Low": {
                        "text": "Moderate to low risk. Proactive engagement recommended.",
                        "actions": [
                            "✉️ Maintain engagement through regular updates",
                            "📦 Consider cross-selling opportunities",
                            "🏆 Include in standard loyalty programs",
                            "📊 Monitor for changes in transaction patterns"
                        ]
                    },
                    "Low": {
                        "text": "Low risk. Continue standard engagement.",
                        "actions": [
                            "📱 Continue standard engagement practices",
                            "👀 Monitor for changes in behavior",
                            "🎯 Include in general marketing campaigns",
                            "💰 Provide annual account review"
                        ]
                    }
                }
                
                with st.container():
                    st.markdown(f"<div class='info-box'><b>{icon} {recommendations[risk_segment]['text']}</b></div>", unsafe_allow_html=True)
                    for action in recommendations[risk_segment]['actions']:
                        st.markdown(f"- {action}")

                # Feature importance
                feature_names = numerical_features.copy()
                ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
                feature_names.extend(ohe.get_feature_names_out(categorical_features))
                
                importance = None
                if hasattr(model, 'coef_'):
                    importance = np.abs(model.coef_[0])
                elif hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                
                if importance is not None:
                    feature_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
                    feature_importance['Importance'] = feature_importance['Importance'] / feature_importance['Importance'].sum()  # Normalize
                    feature_importance = feature_importance.sort_values('Importance', ascending=False).head(10)
                    
                    importance_text = "**📊 Top Factors Influencing Prediction:**\n"
                    for idx, row in feature_importance.iterrows():
                        importance_text += f"- {row['Feature']}: {row['Importance']:.2%}\n"
                    feature_importance_placeholder.markdown(importance_text)
                    
                    # Also show in main area
                    st.markdown("### 📊 Key Factors Analysis")
                    chart_data = feature_importance.iloc[:5].sort_values('Importance')
                    st.bar_chart(chart_data.set_index('Feature'))
                else:
                    feature_importance_placeholder.markdown("**📊 Top Factors Influencing Prediction:**\nFeature importance is not available for this model type.")

                # Downloading report
                st.markdown("### 📥 Download Report")
                report = f"""
Bank Customer Attrition Prediction Report
=======================================
Customer Details:
- Age: {age}
- Job: {job}
- Marital Status: {marital}
- Education: {education}
- Balance: €{balance}
- Housing Loan: {housing}
- Personal Loan: {loan}
- Contact Method: {contact}
- Last Contact: {month} {day}, Duration: {duration}s
- Campaign Contacts: {campaign}
- Days Since Last Contact: {pdays}
- Previous Contacts: {previous}
- Previous Outcome: {poutcome}

Prediction Results:
- Attrition Risk Score: {risk_score:.1%}
- Risk Segment: {risk_segment}
- Recommendation: {recommendations[risk_segment]['text']}

Recommended Actions:
{chr(10).join(['- ' + action for action in recommendations[risk_segment]['actions']])}

Key Factors:
{importance_text if importance is not None else "Feature importance not available."}
"""
                buffer = BytesIO()
                buffer.write(report.encode())
                buffer.seek(0)
                st.download_button(
                    label="📥 Download Prediction Report",
                    data=buffer,
                    file_name="customer_attrition_report.txt",
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"⚠️ Error processing prediction: {str(e)}. Please check input values and try again.")

# Footer
st.markdown("---")
st.markdown("<div class='small-font'>**🏦 Bank Customer Attrition Predictor** | Powered by Streamlit | © 2025 Rithika Reddy Karnati | For support: P2850809@my365.dmu.ac.uk</div>", unsafe_allow_html=True)