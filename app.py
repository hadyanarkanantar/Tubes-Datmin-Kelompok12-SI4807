import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Bank Deposit Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# CACHE DATA & MODELS
# =========================
@st.cache_data
def load_data():
    if os.path.exists("bank.csv"):
        df = pd.read_csv("bank.csv")
        if len(df.columns) == 1:
            df = pd.read_csv("bank.csv", sep=";")
        return df
    return None

@st.cache_resource
def load_models():
    try:
        logreg = joblib.load("logistic_regression_model.pkl")
        naive_bayes = joblib.load("naive_bayes_model.pkl")
        kmeans = joblib.load("kmeans_model.pkl")
        scaler = joblib.load("scaler.pkl")
        model_columns = joblib.load("model_columns.pkl")
        return logreg, naive_bayes, kmeans, scaler, model_columns
    except Exception as e:
        return None, None, None, None, None

df = load_data()
logreg, naive_bayes, kmeans, scaler, model_columns = load_models()

# =========================
# SIDEBAR INFO
# =========================
with st.sidebar:
    if os.path.exists("logo_telkom.png"):
        st.image("logo_telkom.png", use_container_width=True)
    elif os.path.exists("logo_telkom.jpg"):
        st.image("logo_telkom.jpg", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🎓 Identitas Proyek")
    st.markdown("**Program Studi S1 Sistem Informasi**")
    st.markdown("**Fakultas Rekayasa Industri**")
    st.markdown("**Universitas Telkom**")
    st.markdown("---")
    st.caption("Penambangan Data © 2026")

# =========================
# BANNER HEADER UTAMA
# =========================
st.markdown("""
    <div style='background-color:#1E3A8A; padding:20px; border-radius:10px; margin-bottom:25px;'>
        <h2 style='color:white; text-align:center; margin:0;'>🏦 SISTEM PREDIKSI & SEGMENTASI NASABAH BANK</h2>
        <p style='color:#E0E7FF; text-align:center; margin:5px 0 0 0;'>Logistic Regression, Naive Bayes, & K-Means Clustering</p>
    </div>
""", unsafe_allow_html=True)

# =========================
# SISTEM TAB HALAMAN UTAMA
# =========================
tab1, tab2, tab3 = st.tabs(["📊 Visualisasi Data (EDA)", "📈 Kinerja Model", "🔍 Prediksi & Segmentasi Nasabah"])

# -------------------------
# TAB 1: VISUALISASI DATA (Sesuai file IPYNB)
# -------------------------
with tab1:
    st.subheader("Eksplorasi Data Nasabah")
    
    if df is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Data Nasabah", f"{len(df):,}")
        col2.metric("Rata-rata Umur", f"{int(df['age'].mean())} Tahun")
        # Dikembalikan ke mata uang asli dataset (Euro)
        col3.metric("Rata-rata Saldo", f"€ {df['balance'].mean():.2f}")
        
        st.markdown("---")
        
        # Chart 1: Target Deposit & Umur
        fig1, ax1 = plt.subplots(1, 2, figsize=(14, 5))
        sns.countplot(x='deposit', data=df, ax=ax1[0], palette="Set2")
        ax1[0].set_title("Distribusi Target Deposit")
        
        sns.histplot(df['age'], bins=30, kde=True, color="skyblue", ax=ax1[1])
        ax1[1].set_title("Distribusi Umur Nasabah")
        st.pyplot(fig1)
        
        # Chart 2: Saldo & Pekerjaan vs Deposit
        fig2, ax2 = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df['balance'], bins=50, color="lightgreen", ax=ax2[0])
        ax2[0].set_title("Distribusi Saldo Nasabah")
        ax2[0].set_xlim(-5000, 40000)
        
        sns.countplot(x='job', hue='deposit', data=df, ax=ax2[1], palette="Set1")
        ax2[1].set_title("Bidang Pekerjaan vs Deposit")
        ax2[1].tick_params(axis='x', rotation=45)
        st.pyplot(fig2)

    else:
        st.warning("💡 File 'bank.csv' belum terdeteksi. Harap masukkan file dataset ke folder proyek.")

# -------------------------
# TAB 2: KINERJA MODEL
# -------------------------
with tab2:
    st.subheader("Evaluasi Performa Algoritma")
    st.markdown("Hasil evaluasi metrik berdasarkan *training* data yang dilakukan di Jupyter Notebook:")
    
    colA, colB, colC = st.columns(3)
    colA.metric("Akurasi Logistic Regression", "82.58%")
    colB.metric("Akurasi Naive Bayes", "71.79%")
    colC.metric("K-Means Best 'K'", "2 Clusters")
    
    st.markdown("---")
    
    if logreg is not None and model_columns is not None:
        st.markdown("#### Top 12 Feature Importance (Logistic Regression)")
        importance = pd.DataFrame({
            'Feature': model_columns,
            'Coefficient': logreg.coef_[0]
        })
        importance['Abs'] = abs(importance['Coefficient'])
        
        # Diupdate menjadi 12 fitur teratas
        importance = importance.sort_values('Abs', ascending=False).head(12)
        
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        sns.barplot(data=importance, x='Coefficient', y='Feature', palette="viridis", ax=ax3)
        ax3.set_title("12 Faktor Paling Berpengaruh Terhadap Keputusan Deposit")
        st.pyplot(fig3)

# -------------------------
# TAB 3: PREDIKSI & SEGMENTASI
# -------------------------
with tab3:
    st.subheader("Input Data Calon Nasabah")
    
    model_choice = st.radio("Pilih Algoritma Klasifikasi:", ["Logistic Regression", "Naive Bayes"], horizontal=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Kolom Formulir (Dipilah jadi 3 agar 12 inputan tetap rapi)
    with st.container(border=True):
        col_in1, col_in2, col_in3 = st.columns(3)

        with col_in1:
            age = st.number_input("Age (Umur Nasabah)", min_value=18, max_value=100, value=35)
            balance = st.number_input("Balance (Total Saldo)", value=1000)
            day = st.number_input("Day (Tanggal Terakhir Kontak)", min_value=1, max_value=31, value=15)
            duration = st.number_input("Duration (Durasi Telepon - detik)", value=300)

        with col_in2:
            job = st.selectbox("Job (Bidang Pekerjaan)", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"])
            education = st.selectbox("Education (Tingkat Pendidikan)", ["primary", "secondary", "tertiary", "unknown"])
            marital = st.selectbox("Marital Status (Status Pernikahan)", ["divorced", "married", "single"])
            month = st.selectbox("Month (Bulan Terakhir Kontak)", ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])

        with col_in3:
            housing = st.selectbox("Housing Loan (Punya KPR?)", ["no", "yes"])
            loan = st.selectbox("Personal Loan (Pinjaman Pribadi?)", ["no", "yes"])
            default_val = st.selectbox("Default (Punya Kredit Macet?)", ["no", "yes"])
            contact = st.selectbox("Contact (Tipe Kontak)", ["cellular", "telephone", "unknown"])

    # Nilai *default* tersembunyi yang tersisa agar model tidak error
    campaign, pdays, previous = 1, -1, 0
    poutcome = "unknown"

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tombol Eksekusi
    if st.button("🔍 Prediksi & Cek Segmentasi (K-Means)", type="primary", use_container_width=True):
        
        if logreg is None or kmeans is None or scaler is None:
            st.error("⚠️ File model (.pkl) nggak lengkap! Pastiin file logreg, naive_bayes, kmeans, scaler, dan model_columns ada di folder yang sama.")
        else:
            # Mapping inputan ke DataFrame
            input_data = {col: 0 for col in model_columns}

            input_data["age"] = age
            input_data["balance"] = balance
            input_data["day"] = day
            input_data["duration"] = duration
            input_data["campaign"] = campaign
            input_data["pdays"] = pdays
            input_data["previous"] = previous

            if f"job_{job}" in input_data: input_data[f"job_{job}"] = 1
            if f"marital_{marital}" in input_data: input_data[f"marital_{marital}"] = 1
            if f"education_{education}" in input_data: input_data[f"education_{education}"] = 1
            if default_val == "yes" and "default_yes" in input_data: input_data["default_yes"] = 1
            if housing == "yes" and "housing_yes" in input_data: input_data["housing_yes"] = 1
            if loan == "yes" and "loan_yes" in input_data: input_data["loan_yes"] = 1
            if f"contact_{contact}" in input_data: input_data[f"contact_{contact}"] = 1
            if f"month_{month}" in input_data: input_data[f"month_{month}"] = 1
            if f"poutcome_{poutcome}" in input_data: input_data[f"poutcome_{poutcome}"] = 1

            input_df = pd.DataFrame([input_data])
            input_scaled = scaler.transform(input_df)

            # Klasifikasi (Deposit Yes/No)
            model = logreg if model_choice == "Logistic Regression" else naive_bayes
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]
            
            # Clustering (K-Means)
            cluster_result = kmeans.predict(input_scaled)[0]

            st.markdown("---")
            st.subheader("Hasil Analisis")

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.markdown("#### Status Kelayakan Deposit")
                if prediction == 1:
                    st.success("✅ **Deposit YES** (Nasabah berminat)")
                else:
                    st.error("❌ **Deposit NO** (Nasabah tidak berminat)")
                st.metric("Probabilitas", f"{probability*100:.2f}%")
            
            with res_col2:
                st.markdown("#### Segmentasi K-Means")
                st.info(f"🧩 Nasabah masuk ke dalam **Cluster {cluster_result}**")
                st.caption("Berdasarkan algoritma K-Means, profil perilaku dan data finansial nasabah ini memiliki kemiripan dengan nasabah lain di cluster yang sama.")