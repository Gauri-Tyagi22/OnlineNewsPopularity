import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import *

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="News Popularity Prediction", layout="wide")

# ---------------- CSS ---------------- #
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
h1 {
    color: #1f2937;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown("## 📰 Online News Popularity Prediction")
st.caption("Upload dataset, preprocess it, train model and evaluate performance")

# ---------------- SIDEBAR ---------------- #
st.sidebar.header("⚙️ Configuration")

file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

outlier_option = st.sidebar.selectbox("Outlier Detection", ["None", "Isolation Forest"])
feature_method = st.sidebar.selectbox("Feature Selection", ["None", "Variance", "Mutual Info"])
model_name = st.sidebar.selectbox("Model", ["Logistic Regression", "Random Forest", "SVM"])

test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
k = st.sidebar.slider("K-Fold", 3, 10, 5)

train_btn = st.sidebar.button("🚀 Train Model")

# ---------------- FILE CHECK ---------------- #
if file is None:
    st.info("👈 Upload dataset")
    st.stop()

df = pd.read_csv(file)
df.columns = df.columns.str.strip().str.replace(" ", "_")

# REQUIRED COLUMN
if "shares" not in df.columns:
    st.error("Dataset must contain 'shares'")
    st.stop()

# TARGET CREATION
threshold = int(df["shares"].median())
df["popularity"] = (df["shares"] > threshold).astype(int)

# ---------------- TABS ---------------- #
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📄 Overview",
    "📊 EDA",
    "🧹 Cleaning",
    "🎯 Feature Selection",
    "🤖 Training",
    "📌 Results"
])

# ---------------- TAB 1 ---------------- #
with tab1:
    st.subheader("Dataset Overview")
    st.write("Shape:", df.shape)
    st.dataframe(df.head())

# ---------------- TAB 2 ---------------- #
with tab2:
    st.subheader("EDA")

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(df.isnull().sum())

    with col2:
        fig, ax = plt.subplots()
        sns.countplot(x=df["popularity"], ax=ax)
        st.pyplot(fig)

# ---------------- TAB 3 ---------------- #
with tab3:
    st.subheader("Cleaning")

    df_clean = df.fillna(df.median(numeric_only=True))

    for col in df_clean.columns:
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            df_clean[col] = LabelEncoder().fit_transform(df_clean[col].astype(str))

    df_clean = df_clean.drop(columns=["url", "timedelta"], errors="ignore")

    X = df_clean.drop(columns=["popularity", "shares"])
    y = df_clean["popularity"]

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    if outlier_option == "Isolation Forest":
        iso = IsolationForest(contamination=0.05)
        mask = iso.fit_predict(X) == 1
        X = X[mask]
        y = y[mask]

    st.success("Cleaning Done ✅")

# ---------------- TAB 4 ---------------- #
with tab4:
    st.subheader("Feature Selection")

    if feature_method == "Variance":
        selector = VarianceThreshold(0.01)
        X = selector.fit_transform(X)

    elif feature_method == "Mutual Info":
        mi = mutual_info_classif(X, y)
        idx = np.where(mi > 0)[0]
        if len(idx) > 0:
            X = X[:, idx]

    st.write("Shape:", X.shape)

# ---------------- TAB 5 ---------------- #
with tab5:
    st.subheader("Training")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    if model_name == "Random Forest":
        model = RandomForestClassifier()
    elif model_name == "SVM":
        model = SVC()
    else:
        model = LogisticRegression(max_iter=1000)

    if st.button("🚀 Train Model"):

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=k)

        # ✅ STORE EVERYTHING
        st.session_state.trained = True
        st.session_state.model = model
        st.session_state.X_train = X_train
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        st.session_state.y_pred = y_pred
        st.session_state.cv = cv_scores

        st.success("✅ Model Trained Successfully!")


# ---------------- TAB 6 ---------------- #
# ---------------- TAB 6 ---------------- #
with tab6:
    st.subheader("📌 Results")

    if "trained" in st.session_state and st.session_state.trained:

        y_test = st.session_state.y_test
        y_pred = st.session_state.y_pred
        cv_scores = st.session_state.cv
        model = st.session_state.model
        X_train = st.session_state.X_train
        y_train = st.session_state.y_train

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{acc:.4f}")
        col2.metric("Precision", f"{prec:.4f}")
        col3.metric("Recall", f"{rec:.4f}")
        col4.metric("F1 Score", f"{f1:.4f}")

        # Overfitting check
        st.subheader("🧠 Model Analysis")

        train_acc = model.score(X_train, y_train)

        st.write(f"Training Accuracy: {train_acc:.4f}")
        st.write(f"Testing Accuracy: {acc:.4f}")

        if train_acc - acc > 0.1:
            st.error("⚠️ Overfitting detected")
        elif acc < 0.6:
            st.warning("⚠️ Underfitting detected")
        else:
            st.success("✅ Model is well-fitted")

        # K-Fold
        st.write("### K-Fold Scores")
        st.dataframe(pd.DataFrame(cv_scores, columns=["value"]))

        # Confusion Matrix
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", ax=ax)
        st.pyplot(fig)

        # Classification Report
        st.write("### Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())

    else:
        st.warning("⚠️ Please train model first from Training tab")
