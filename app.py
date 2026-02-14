"""
Credit Card Fraud Detection - Streamlit Web Application
Interactive ML Model Demonstration
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                              recall_score, f1_score, matthews_corrcoef,
                              confusion_matrix, classification_report)
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    model_files = {
        'Logistic Regression': 'logistic_regression.pkl',
        'Decision Tree': 'decision_tree.pkl',
        'KNN': 'knn.pkl',
        'Naive Bayes': 'naive_bayes.pkl',
        'Random Forest': 'random_forest.pkl',
        'XGBoost': 'xgboost.pkl'
    }
    
    for model_name, filename in model_files.items():
        try:
            with open(f'model/{filename}', 'rb') as f:
                models[model_name] = pickle.load(f)
        except FileNotFoundError:
            st.warning(f"Model file {filename} not found. Please train the models first.")
            return None
    
    return models

@st.cache_resource
def load_scaler():
    """Load the fitted scaler"""
    try:
        with open('model/scaler.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return StandardScaler()

def calculate_metrics(y_true, y_pred, y_pred_proba):
    """Calculate all evaluation metrics"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'AUC Score': roc_auc_score(y_true, y_pred_proba),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1 Score': f1_score(y_true, y_pred),
        'MCC Score': matthews_corrcoef(y_true, y_pred)
    }
    return metrics

def plot_confusion_matrix(cm, model_name):
    """Create confusion matrix heatmap"""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Fraud'],
        y=['Actual Normal', 'Actual Fraud'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 20},
        showscale=True
    ))
    
    fig.update_layout(
        title=f'Confusion Matrix - {model_name}',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        width=500,
        height=400
    )
    
    return fig

def plot_metrics_comparison(metrics_dict):
    """Create bar chart comparing all metrics"""
    metrics_df = pd.DataFrame([metrics_dict])
    
    fig = go.Figure()
    
    for metric in metrics_df.columns:
        fig.add_trace(go.Bar(
            name=metric,
            x=[metric],
            y=[metrics_df[metric].values[0]],
            text=[f'{metrics_df[metric].values[0]:.4f}'],
            textposition='auto',
        ))
    
    fig.update_layout(
        title='Model Performance Metrics',
        xaxis_title='Metrics',
        yaxis_title='Score',
        yaxis_range=[0, 1.1],
        showlegend=False,
        height=400
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">💳 Credit Card Fraud Detection System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Configuration")
        st.markdown("### Model Selection")
        
        # Load models
        models = load_models()
        
        if models is None:
            st.error("⚠️ Models not loaded. Please train models first.")
            st.stop()
        
        # Model selection dropdown
        selected_model = st.selectbox(
            "Choose a Classification Model:",
            list(models.keys()),
            help="Select a model to evaluate on your test data"
        )
        
        st.markdown("---")
        st.markdown("### 📊 Available Models")
        st.markdown("""
        - **Logistic Regression**
        - **Decision Tree**
        - **K-Nearest Neighbors**
        - **Naive Bayes**
        - **Random Forest**
        - **XGBoost**
        """)
        
        st.markdown("---")
        st.info("📁 Upload your test dataset in CSV format")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📁 Dataset Selection")
        
        # Dataset choice
        dataset_choice = st.radio(
            "Choose your dataset source:",
            ["Use existing creditcard.csv dataset", "Upload new dataset"],
            index=0,
            help="Select whether to use the existing dataset or upload your own"
        )
        
        uploaded_file = None
        use_existing = dataset_choice == "Use existing creditcard.csv dataset"
        
        if not use_existing:
            uploaded_file = st.file_uploader(
                "Upload Test Data (CSV format)",
                type=['csv'],
                help="Upload credit card transaction data with features V1-V28, Amount, and Time"
            )
        else:
            st.info("🔄 Using existing creditcard.csv dataset from model/ directory")
    
    with col2:
        st.header("ℹ️ Instructions")
        st.markdown("""
        1. Choose dataset (existing or upload)
        2. Select a model from sidebar
        3. View predictions & metrics
        4. Analyze confusion matrix
        """)
    
    # Load dataset based on user choice
    test_data = None
    
    if use_existing:
        # Load existing creditcard.csv dataset
        try:
            test_data = pd.read_csv('model/creditcard.csv')
            st.success(f"✅ Existing dataset loaded successfully! Shape: {test_data.shape}")
            
            # Use a sample for better performance (optional - can be removed)
            if len(test_data) > 10000:
                test_data = test_data.sample(n=10000, random_state=42)
                st.info(f"📊 Using a sample of 10,000 transactions for demonstration")
        except FileNotFoundError:
            st.error("❌ creditcard.csv not found in model/ directory. Please ensure the file exists.")
            st.stop()
        except Exception as e:
            st.error(f"❌ Error loading existing dataset: {str(e)}")
            st.stop()
    
    if uploaded_file is not None:
        # Load uploaded data
        try:
            test_data = pd.read_csv(uploaded_file)
            st.success(f"✅ Uploaded dataset loaded successfully! Shape: {test_data.shape}")
        except Exception as e:
            st.error(f"❌ Error loading uploaded file: {str(e)}")
            st.stop()
    
    # Process data if available (either existing or uploaded)
    if test_data is not None:
        try:
            # Show data preview
            with st.expander("🔍 Preview Test Data (First 5 rows)"):
                st.dataframe(test_data.head())
            
            # Check if Class column exists
            if 'Class' not in test_data.columns:
                st.error("❌ 'Class' column not found in dataset. Please ensure your dataset has a 'Class' column.")
                st.stop()
            
            # Prepare data
            X_test = test_data.drop('Class', axis=1)
            y_test = test_data['Class']
            
            # Scale data
            scaler = load_scaler()
            X_test_scaled = scaler.transform(X_test)
            
            # Get selected model
            model = models[selected_model]
            
            # Make predictions
            with st.spinner(f'Making predictions with {selected_model}...'):
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            st.markdown("---")
            
            # Display results
            st.header(f"📊 Results for {selected_model}")
            
            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Display metrics in columns
            st.subheader("📈 Evaluation Metrics")
            
            metric_cols = st.columns(3)
            metric_items = list(metrics.items())
            
            for idx, (metric_name, metric_value) in enumerate(metric_items):
                col_idx = idx % 3
                with metric_cols[col_idx]:
                    st.metric(
                        label=metric_name,
                        value=f"{metric_value:.4f}",
                        delta=None
                    )
            
            # Metrics visualization
            st.plotly_chart(plot_metrics_comparison(metrics), use_container_width=True)
            
            st.markdown("---")
            
            # Confusion Matrix and Classification Report
            col_cm, col_report = st.columns([1, 1])
            
            with col_cm:
                st.subheader("🔢 Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = plot_confusion_matrix(cm, selected_model)
                st.plotly_chart(fig_cm, use_container_width=True)
                
                # Additional confusion matrix stats
                tn, fp, fn, tp = cm.ravel()
                st.markdown(f"""
                **Breakdown:**
                - True Negatives: {tn}
                - False Positives: {fp}
                - False Negatives: {fn}
                - True Positives: {tp}
                """)
            
            with col_report:
                st.subheader("📋 Classification Report")
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).transpose()
                
                # Format and display
                st.dataframe(
                    report_df.style.background_gradient(cmap='RdYlGn', subset=['f1-score'])
                                   .format("{:.3f}"),
                    height=300
                )
            
            # Prediction distribution
            st.markdown("---")
            st.subheader("📊 Prediction Distribution")
            
            col_dist1, col_dist2 = st.columns(2)
            
            with col_dist1:
                # Actual vs Predicted counts
                comparison_data = pd.DataFrame({
                    'Actual': y_test.value_counts().sort_index(),
                    'Predicted': pd.Series(y_pred).value_counts().sort_index()
                })
                
                fig_comparison = go.Figure(data=[
                    go.Bar(name='Actual', x=['Normal', 'Fraud'], y=comparison_data['Actual']),
                    go.Bar(name='Predicted', x=['Normal', 'Fraud'], y=comparison_data['Predicted'])
                ])
                
                fig_comparison.update_layout(
                    title='Actual vs Predicted Distribution',
                    barmode='group',
                    height=400
                )
                
                st.plotly_chart(fig_comparison, use_container_width=True)
            
            with col_dist2:
                # Prediction confidence distribution
                fig_conf = px.histogram(
                    y_pred_proba,
                    nbins=50,
                    title='Prediction Confidence Distribution',
                    labels={'value': 'Fraud Probability', 'count': 'Frequency'}
                )
                fig_conf.update_layout(height=400)
                st.plotly_chart(fig_conf, use_container_width=True)
            
            # Download predictions
            st.markdown("---")
            st.subheader("💾 Download Predictions")
            
            predictions_df = test_data.copy()
            predictions_df['Predicted_Class'] = y_pred
            predictions_df['Fraud_Probability'] = y_pred_proba
            
            csv = predictions_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv,
                file_name=f"predictions_{selected_model.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"❌ Error processing data: {str(e)}")
            st.info("Please ensure your CSV file has the correct format with required columns.")
    
    else:
        # Show information when no dataset is available
        if not use_existing and uploaded_file is None:
            st.info("👆 Please upload a test dataset to begin evaluation")
        
        st.markdown("---")
        st.header("📚 About This Application")
        
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.markdown("""
            ### 🎯 Purpose
            This application demonstrates multiple machine learning classification models
            for credit card fraud detection. It allows you to:
            
            - Use existing creditcard.csv dataset immediately
            - Upload custom test datasets
            - Select different ML models
            - View comprehensive evaluation metrics
            - Analyze confusion matrices
            - Download predictions
            """)
        
        with col_info2:
            st.markdown("""
            ### 🤖 Available Models
            
            1. **Logistic Regression** - Linear classification
            2. **Decision Tree** - Tree-based decisions
            3. **KNN** - Neighbor-based classification
            4. **Naive Bayes** - Probabilistic approach
            5. **Random Forest** - Ensemble of trees
            6. **XGBoost** - Gradient boosting
            """)
        
        st.markdown("---")
        st.markdown("""
        ### 📊 Dataset Options
        
        **Existing Dataset (creditcard.csv):**
        - 284,807 credit card transactions
        - 30 features (V1-V28, Time, Amount)
        - Highly imbalanced: 99.83% normal, 0.17% fraudulent
        - Ready to use immediately
        
        **Upload Custom Dataset:**
        Your CSV file should contain:
        - Features V1 through V28 (PCA transformed)
        - Time feature
        - Amount feature  
        - Class label (0 = Normal, 1 = Fraud)
        """)

if __name__ == "__main__":
    main()
