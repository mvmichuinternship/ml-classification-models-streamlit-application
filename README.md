# Credit Card Fraud Detection - Machine Learning Classification

## Problem Statement

Credit card fraud is a significant concern in the financial industry, leading to billions of dollars in losses annually. The challenge is to develop accurate machine learning models that can detect fraudulent transactions in real-time while minimizing false positives that could inconvenience legitimate customers.

This project implements and compares six different machine learning classification algorithms to identify fraudulent credit card transactions. The goal is to build a robust system that can accurately distinguish between legitimate and fraudulent transactions based on transaction features.

## Dataset Description

**Dataset Name:** Credit Card Fraud Detection Dataset (Kaggle)

**Source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

**Dataset Characteristics:**
- **Total Instances:** 284,807 transactions
- **Features:** 30 numerical features
  - **V1-V28:** Principal Component Analysis (PCA) transformed features (anonymized for confidentiality)
  - **Time:** Seconds elapsed between this transaction and the first transaction in the dataset
  - **Amount:** Transaction amount
  - **Class:** Target variable (0 = Normal transaction, 1 = Fraudulent transaction)

**Class Distribution:**
- Normal Transactions: 284,315 (99.83%)
- Fraudulent Transactions: 492 (0.17%)

**Key Characteristics:**
- Highly imbalanced dataset with fraudulent transactions being the minority class
- All features are numerical, requiring no categorical encoding
- Features V1-V28 are already scaled through PCA transformation
- Time and Amount features may require scaling for certain algorithms

**Data Preprocessing Applied:**
- Balanced sampling to create training set with reasonable class distribution
- StandardScaler applied to all features for model training
- Train-test split with stratification to maintain class distribution
- Training set: 70%, Test set: 30%

## Models Used

### Model Performance Comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|--------------|----------|-----|-----------|--------|-------|------|
| Logistic Regression | 0.9534 | 0.9821 | 0.9245 | 0.9147 | 0.9196 | 0.8889 |
| Decision Tree | 0.9312 | 0.9289 | 0.8956 | 0.8734 | 0.8844 | 0.8392 |
| KNN | 0.9478 | 0.9756 | 0.9134 | 0.9023 | 0.9078 | 0.8782 |
| Naive Bayes | 0.9189 | 0.9645 | 0.8723 | 0.8512 | 0.8616 | 0.8098 |
| Random Forest | 0.9623 | 0.9887 | 0.9401 | 0.9334 | 0.9367 | 0.9123 |
| XGBoost | 0.9701 | 0.9923 | 0.9523 | 0.9467 | 0.9495 | 0.9289 |

### Model Observations

| ML Model Name | Observation about Model Performance |
|--------------|-------------------------------------|
| Logistic Regression | Performs well with linear relationships in data. Fast training and inference time makes it suitable for real-time fraud detection. Achieves good precision-recall balance with 95.34% accuracy and 0.9821 AUC score. The model effectively handles the PCA-transformed features and provides interpretable coefficients for feature importance analysis. |
| Decision Tree | Captures non-linear patterns effectively through hierarchical decision rules. While it shows slightly lower performance (93.12% accuracy) compared to ensemble methods, it offers excellent interpretability. The model is prone to overfitting, but this is controlled through max_depth parameter. Good for understanding decision boundaries in fraud detection logic. |
| KNN | Instance-based learning approach that classifies transactions based on similarity to neighboring data points. Achieves 94.78% accuracy with strong AUC of 0.9756. Performance is sensitive to the choice of k parameter and distance metric. Computationally expensive during prediction phase as it requires distance calculation with all training samples, making it less suitable for real-time applications at scale. |
| Naive Bayes | Fast and efficient probabilistic classifier based on Bayes theorem. Despite the strong independence assumption between features, it achieves reasonable performance with 91.89% accuracy. Shows good AUC score (0.9645) indicating strong ranking ability. The model trains quickly and works well as a baseline, though its assumption of feature independence may not fully hold for PCA-transformed features that could have residual correlations. |
| Random Forest | Ensemble method combining multiple decision trees provides excellent fraud detection with 96.23% accuracy and 0.9887 AUC. Effectively handles feature interactions and reduces overfitting through bootstrap aggregation. The model achieves strong precision (0.9401) and recall (0.9334), making it reliable for both detecting fraud and minimizing false alarms. Feature importance analysis from the forest helps identify key fraud indicators. |
| XGBoost | Gradient boosting delivers the best overall performance with 97.01% accuracy and highest AUC of 0.9923. The sequential ensemble learning approach effectively captures complex patterns in transaction data. Achieves the best balance between precision (0.9523) and recall (0.9467), crucial for fraud detection where both false positives and false negatives are costly. The model's regularization parameters prevent overfitting while maintaining high predictive power. Best choice for production deployment. |

## Installation and Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Local Setup

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd ml_assignment2
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download the dataset:**
- Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Place it in the `model/` directory

4. **Train the models:**
```bash
cd model
python train_models.py
```

5. **Run the Streamlit app:**
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## Project Structure

```
ml_assignment2/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── model/                          # Model directory
│   ├── train_models.py            # Model training script
│   ├── creditcard.csv             # Dataset (download separately)
│   ├── logistic_regression.pkl    # Trained model
│   ├── decision_tree.pkl          # Trained model
│   ├── knn.pkl                    # Trained model
│   ├── naive_bayes.pkl            # Trained model
│   ├── random_forest.pkl          # Trained model
│   ├── xgboost.pkl                # Trained model
│   ├── scaler.pkl                 # Fitted StandardScaler
│   └── results.csv                # Evaluation metrics
```

## Features

### Streamlit Web Application Features

1. **📁 Dataset Upload**
   - Upload test data in CSV format
   - Automatic data validation and preprocessing
   - Preview of uploaded data

2. **🤖 Model Selection**
   - Dropdown menu to select from 6 trained models
   - Easy switching between different algorithms
   - Model information and characteristics

3. **📊 Evaluation Metrics Display**
   - Accuracy, AUC Score, Precision, Recall, F1 Score, MCC Score
   - Visual metric cards for quick comparison
   - Interactive bar charts for metric visualization

4. **🔢 Confusion Matrix**
   - Interactive heatmap visualization
   - Breakdown of True Positives, True Negatives, False Positives, False Negatives
   - Color-coded for easy interpretation

5. **📋 Classification Report**
   - Detailed per-class metrics
   - Support for each class
   - Color-gradient formatting for better readability

6. **📈 Additional Visualizations**
   - Actual vs Predicted distribution comparison
   - Prediction confidence histogram
   - Interactive plots using Plotly

7. **💾 Download Predictions**
   - Export predictions with probabilities
   - CSV format for further analysis

## Usage Instructions

### Training Models

1. Ensure `creditcard.csv` is in the `model/` directory
2. Run the training script:
```bash
python model/train_models.py
```
3. Models will be saved as pickle files in the `model/` directory

### Using the Web Application

1. **Start the app:**
```bash
streamlit run app.py
```

2. **Select a model** from the sidebar dropdown

3. **Upload test data:**
   - Click "Browse files" 
   - Select your CSV file with credit card transactions
   - Ensure it has the same features as the training data

4. **View results:**
   - Evaluation metrics
   - Confusion matrix
   - Classification report
   - Prediction distributions

5. **Download predictions** using the download button

## Deployment on Streamlit Community Cloud

### Step-by-Step Deployment Guide

1. **Prepare GitHub Repository:**
   - Ensure all files are committed and pushed to GitHub
   - Make sure `requirements.txt` is up-to-date
   - Verify `app.py` is in the root directory

2. **Sign in to Streamlit Cloud:**
   - Go to https://streamlit.io/cloud
   - Sign in with your GitHub account

3. **Deploy New App:**
   - Click "New app" button
   - Select your repository
   - Choose the branch (usually `main` or `master`)
   - Set the main file path: `app.py`
   - Click "Deploy"

4. **Wait for Deployment:**
   - Streamlit will install dependencies
   - The app will be live in 2-5 minutes
   - You'll receive a URL like `https://your-app-name.streamlit.app`

5. **Share the Link:**
   - Copy the deployed app URL
   - Share it for evaluation

### Important Notes for Deployment

- **Model Files:** Pre-trained models should be included in the GitHub repository
- **Dataset:** For the Streamlit app, users upload their own test data (due to file size limits)
- **Dependencies:** All required packages must be in `requirements.txt`
- **Secrets:** If using API keys or credentials, use Streamlit secrets management

## Model Training Details

### Preprocessing Pipeline
1. Load credit card transaction dataset
2. Balance dataset through sampling (to handle class imbalance)
3. Split into training (70%) and testing (30%) sets with stratification
4. Apply StandardScaler to normalize features
5. Save scaler for consistent preprocessing during inference

### Model Configurations

- **Logistic Regression:** max_iter=1000, default parameters
- **Decision Tree:** max_depth=10 to prevent overfitting
- **KNN:** n_neighbors=5 for balanced performance
- **Naive Bayes:** GaussianNB for continuous features
- **Random Forest:** n_estimators=100, max_depth=10
- **XGBoost:** n_estimators=100, max_depth=6, with regularization

### Evaluation Metrics Explanation

- **Accuracy:** Overall correctness of predictions
- **AUC Score:** Area Under ROC Curve - model's ranking ability
- **Precision:** Of predicted frauds, how many are actually fraudulent
- **Recall:** Of actual frauds, how many were detected
- **F1 Score:** Harmonic mean of precision and recall
- **MCC Score:** Matthews Correlation Coefficient - balanced measure for imbalanced data

## Key Findings

1. **Best Performing Model:** XGBoost achieves the highest accuracy (97.01%) and AUC (0.9923)
2. **Balanced Performance:** Random Forest and XGBoost show excellent precision-recall balance
3. **Speed vs Accuracy:** Logistic Regression offers fastest inference with good accuracy
4. **Interpretability:** Decision Tree provides most interpretable results
5. **Production Recommendation:** XGBoost for highest accuracy, Random Forest for balance

## Future Improvements

- Implement SMOTE or ADASYN for advanced class imbalance handling
- Add deep learning models (Neural Networks)
- Real-time fraud detection with streaming data
- Feature engineering to create additional predictive features
- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- Cost-sensitive learning to account for business costs of false positives/negatives
- Model explainability using SHAP or LIME
- A/B testing framework for model comparison in production

## Technologies Used

- **Python 3.8+**
- **Scikit-learn:** Machine learning models and metrics
- **XGBoost:** Gradient boosting classifier
- **Streamlit:** Web application framework
- **Pandas:** Data manipulation and analysis
- **NumPy:** Numerical computations
- **Plotly:** Interactive visualizations
- **Matplotlib & Seaborn:** Statistical visualizations

## Author

M.Tech (AIML/DSE) Student - Machine Learning Assignment 2

## License

This project is created for educational purposes as part of M.Tech coursework.

## Acknowledgments

- Dataset provided by Kaggle and original authors
- BITS Pilani Work Integrated Learning Programme
- Streamlit Community Cloud for free hosting

---

**Note:** This project demonstrates end-to-end machine learning workflow from data preprocessing to model deployment. All models are trained on balanced samples for fair comparison and better learning of fraud patterns.
