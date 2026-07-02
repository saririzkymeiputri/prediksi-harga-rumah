import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model dan data pendukung
model = joblib.load('model.pkl')
columns = joblib.load('columns.pkl')
defaults = joblib.load('defaults.pkl')

st.title("🏠 Prediksi Harga Rumah")
st.write("Masukkan detail rumah untuk memprediksi harga jualnya")

# Form input dari user
col1, col2 = st.columns(2)

with col1:
    gr_liv_area = st.number_input("Luas Area Tinggal (sqft)", min_value=300, max_value=6000, value=1500)
    overall_qual = st.selectbox("Kualitas Rumah", 
        ['Very_Poor', 'Poor', 'Fair', 'Below_Average', 'Average', 
         'Above_Average', 'Good', 'Very_Good', 'Excellent', 'Very_Excellent'], index=4)
    year_built = st.number_input("Tahun Dibangun", min_value=1900, max_value=2026, value=2000)

with col2:
    total_bsmt_sf = st.number_input("Luas Basement (sqft)", min_value=0, max_value=3000, value=800)
    garage_cars = st.slider("Kapasitas Garasi (mobil)", 0, 4, 2)
    full_bath = st.slider("Jumlah Kamar Mandi", 0, 4, 2)

if st.button("Prediksi Harga"):
    # Mulai dari nilai default untuk SEMUA kolom
    input_data = pd.DataFrame([defaults])

    # Timpa dengan input yang dipilih user
    input_data['GrLivArea'] = gr_liv_area
    input_data['TotalBsmtSF'] = total_bsmt_sf
    input_data['YearBuilt'] = year_built
    input_data['GarageCars'] = garage_cars
    input_data['FullBath'] = full_bath

    # Handle kolom OverallQual (karena hasil one-hot encoding)
    qual_col = f'OverallQual_{overall_qual}'
    for c in input_data.columns:
        if c.startswith('OverallQual_'):
            input_data[c] = 0
    if qual_col in input_data.columns:
        input_data[qual_col] = 1

    # Pastikan urutan & jumlah kolom PERSIS sama seperti saat training
    input_data = input_data.reindex(columns=columns, fill_value=0)

    # Prediksi (hasil masih dalam skala log, harus dibalikin)
    pred_log = model.predict(input_data)[0]
    pred_harga = np.expm1(pred_log)

    st.success(f"### Estimasi Harga: ${pred_harga:,.0f}")
