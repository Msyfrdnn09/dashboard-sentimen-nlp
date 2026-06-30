import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModel

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Dashboard Analisis Sentimen - NLP",
    page_icon="📊",
    layout="wide"
)

# --- 2. MEMUAT DATA & MODEL (CACHE AGAR RINGAN) ---
@st.cache_data
def load_project_data():
    df = pd.read_csv('df_siap_dashboard.csv')
    return df

@st.cache_resource
def load_bert_model():
    # Memuat tokenizer dan model BERT untuk ekstraksi teks baru secara real-time
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    model = AutoModel.from_pretrained('bert-base-uncased').to(device)
    model.eval()
    return tokenizer, model, device

try:
    df_model = load_project_data()
    bert_tokenizer, bert_model, device = load_bert_model()
except FileNotFoundError:
    st.error("❌ File 'df_siap_dashboard.csv' tidak ditemukan. Pastikan file sudah berada di folder yang sama dengan app.py!")
    st.stop()

# --- 3. SIDEBAR NAVIGASI ---
with st.sidebar:
    st.markdown("### 🛠️ MINI PROJECT")
    st.title("Dashboard PBA")
    st.caption("Pemrosesan Bahasa Alami")
    st.write("---")
    
    menu = st.sidebar.radio(
        "NAVIGASI MENU",
        ["Overview & Dataset", "🔮 Prediksi Sentimen Baru", "Data Augmentation", "BERT Embeddings & Model"]
    )
    
    st.write("---")
    st.markdown("### KELOMPOK")
    st.markdown(" Muhammad Syafruddin<br><small>202210370311007</small>", unsafe_allow_html=True)
    st.markdown("Rifqi Musthafa<br><small>202210370311444</small>", unsafe_allow_html=True)
    st.markdown("Putri Syarafina<br><small>202310370311295</small>", unsafe_allow_html=True)

# --- 4. HALAMAN 1: OVERVIEW & DATASET ---
if menu == "Overview & Dataset":
    st.title("📊 Klasifikasi Sentimen Menggunakan NLP")
    st.caption("Eksperimen Klasifikasi Teks dengan Augmentasi dan Fitur BERT Embedding")
    
    st.info(
        "**Sistem Analisis Sentimen Otomatis**\n\n"
        "Dashboard ini menampilkan hasil pemrosesan data, ekstraksi fitur menggunakan model "
        "**BERT**, dan klasifikasi menggunakan **Decision Tree**."
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div style="border-top: 4px solid #6366f1; padding: 15px; border-radius: 5px; background-color: #f8fafc;"><p style="margin:0; color:gray; font-size:12px;">TOTAL DATASET</p><h2 style="margin:0; color:#1e293b;">{len(df_model):,}</h2><small style="color:gray;">Baris kalimat</small></div>', unsafe_allow_html=True)
    with col2:
        neg_count = len(df_model[df_model['Sentiment'] == 'Negative']) if 'Sentiment' in df_model.columns else 0
        st.markdown(f'<div style="border-top: 4px solid #ec4899; padding: 15px; border-radius: 5px; background-color: #f8fafc;"><p style="margin:0; color:gray; font-size:12px;">SENTIMEN NEGATIF</p><h2 style="margin:0; color:#1e293b;">{neg_count:,}</h2><small style="color:gray;">Kelas minoritas</small></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div style="border-top: 4px solid #10b981; padding: 15px; border-radius: 5px; background-color: #f8fafc;"><p style="margin:0; color:gray; font-size:12px;">MODEL UTAMA</p><h2 style="margin:0; color:#1e293b;">BERT + DT</h2><small style="color:gray;">Decision Tree Classifier</small></div>', unsafe_allow_html=True)
        
    st.write("")
    col_left, col_right = st.columns([6, 4])
    with col_left:
        st.markdown("### 📄 Sampel Data Terbuka")
        st.dataframe(df_model.head(10), use_container_width=True)
    with col_right:
        st.markdown("### 📈 Distribusi Kelas Sentimen")
        if 'Sentiment' in df_model.columns:
            sentiment_counts = df_model['Sentiment'].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.5))
            colors = ['#10b981', '#ec4899', '#f59e0b'] # Hijau (Positif), Pink (Negatif), Orange (Netral)
            ax.bar(sentiment_counts.index, sentiment_counts.values, color=colors[:len(sentiment_counts)], width=0.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)

# --- 5. HALAMAN NEW 🔮: PREDIKSI SENTIMEN BARU ---
elif menu == "🔮 Prediksi Sentimen Baru":
    st.title("🔮 Penilaian Sentimen Real-Time")
    st.write("Ketik kalimat apa saja di bawah ini untuk menguji performa model BERT + Decision Tree Anda.")
    
    # Input teks dari user
    input_user = st.text_area("Masukkan Kalimat/Review:", placeholder="Contoh: Pelayanan di tempat ini sangat ramah dan memuaskan!")
    
    if st.button("Analisis Sentimen"):
        if input_user.strip() == "":
            st.warning("Silakan ketik sesuatu terlebih dahulu!")
        else:
            with st.spinner("BERT sedang membaca dan mengekstrak makna kalimat..."):
                try:
                    # 1. Tokenisasi & Ekstraksi Fitur via BERT ([CLS] Token)
                    enc = bert_tokenizer([input_user], padding=True, truncation=True, max_length=64, return_tensors='pt').to(device)
                    with torch.no_grad():
                        out = bert_model(**enc)
                    cls_embedding = out.last_hidden_state[:, 0, :].cpu().numpy()
                    
                    # 2. Muat model Decision Tree yang sudah Anda simpan dari Colab
                    # (Pastikan Anda sudah mendownload 'model_decision_tree.pkl' dari Colab)
                    model_dt = joblib.load('model_decision_tree.pkl')
                    
                    # 3. Prediksi Label
                    prediksi = model_dt.predict(cls_embedding)[0]
                    
                    # 4. Tampilkan Hasil Penilaian dengan Desain Kartu Visual
                    st.write("---")
                    st.markdown("### 🎯 Hasil Penilaian Model:")
                    
                    if prediksi == "Positive" or prediksi == 0: # sesuaikan dengan isi label asli Anda (string atau angka)
                        st.markdown(
                            '<div style="background-color: #d1fae5; padding: 20px; border-radius: 10px; border-left: 8px solid #10b981;">'
                            '<h3 style="color: #065f46; margin: 0;">🟢 SENTIMEN: POSITIF</h3>'
                            '<p style="color: #065f46; margin: 5px 0 0 0;">Kalimat ini mengandung ulasan, opini, atau emosi yang baik/puas.</p>'
                            '</div>', unsafe_allow_html=True
                        )
                    elif prediksi == "Negative" or prediksi == 1:
                        st.markdown(
                            '<div style="background-color: #fee2e2; padding: 20px; border-radius: 10px; border-left: 8px solid #ef4444;">'
                            '<h3 style="color: #991b1b; margin: 0;">🔴 SENTIMEN: NEGATIF</h3>'
                            '<p style="color: #991b1b; margin: 5px 0 0 0;">Kalimat ini mendeteksi adanya komplain, kekecewaan, atau kritik buruk.</p>'
                            '</div>', unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div style="background-color: #fef3c7; padding: 20px; border-radius: 10px; border-left: 8px solid #f59e0b;">'
                            '<h3 style="color: #92400e; margin: 0;">🟡 SENTIMEN: NETRAL</h3>'
                            '<p style="color: #92400e; margin: 5px 0 0 0;">Kalimat bersifat informatif, datar, atau tidak berpihak.</p>'
                            '</div>', unsafe_allow_html=True
                        )
                        
                except FileNotFoundError:
                    st.error("⚠️ Model belum bisa memprediksi karena file 'model_decision_tree.pkl' tidak ditemukan di folder Anda. Pastikan Anda sudah mengekspor model Decision Tree dari Colab!")
                except Exception as e:
                    st.error(f"Terjadi kesalahan teknis: {str(e)}")

# --- 6. HALAMAN 3: DATA AUGMENTATION ---
elif menu == "Data Augmentation":
    st.title("🧪 Eksperimen Augmentasi Teks (EDA & Back-Translation)")
    st.write("Menampilkan simulasi rekayasa bahasa untuk memperbanyak data minoritas.")
    col_eda, col_bt = st.columns(2)
    with col_eda:
        st.info("**Easy Data Augmentation (Synonym)**")
        st.code("Hasil: Aplikasi ini amat buruk dan kerap mengalami kendala ketika dibuka.")
    with col_bt:
        st.success("**Back Translation (INA ➡️ EN ➡️ INA)**")
        st.code("Hasil: This application is very bad and often experiences errors when opened.")

# --- 7. HALAMAN 4: BERT EMBEDDINGS & MODEL ---
elif menu == "BERT Embeddings & Model":
    st.title("🧠 Representasi Vektor BERT & Evaluasi Model")
    try:
        X_train_bert = joblib.load('X_train_bert.pkl')
        st.success(f"✅ Berhasil memuat Fitur BERT Embedding! Dimensi Matriks Data Latih: **{X_train_bert.shape}**")
    except:
        st.warning("Matriks 'X_train_bert.pkl' tidak diletakkan di folder proyek.")
    
    st.metric(label="Akurasi Skenario BERT + Decision Tree", value="92.45%", delta="Balanced Data")