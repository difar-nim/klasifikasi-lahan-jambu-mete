import pandas as pd
import streamlit as st
from engine import muat_model_hibrida, prediksi_kesesuaian_lahan

st.set_page_config(
    page_title="SPK Kesesuaian Lahan Jambu Mete - Sultra",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource
def inisialisasi_engine():
    return muat_model_hibrida()


PRESET_SKENARIO = {
    "Input Manual (Default Optimal)": {
        "bulan_basah": 5, "bulan_kering": 4, "corg_pct": 2.9, "debu_pct": 25.0,
        "elev_m": 85.0, "hujan_mm": 1650.0, "ktk_cmol": 18.5, "lereng_pct": 4.0,
        "liat_pct": 25.0, "pasir_pct": 50.0, "ph": 6.2, "rh_pct": 75.0, "suhu_wc_C": 27.5,
    },
    "Skenario 1 - Dataran Rendah Optimal (Muna / Konsel)": {
        "bulan_basah": 5, "bulan_kering": 4, "corg_pct": 3.0, "debu_pct": 24.0,
        "elev_m": 75.0, "hujan_mm": 1600.0, "ktk_cmol": 19.0, "lereng_pct": 3.5,
        "liat_pct": 26.0, "pasir_pct": 50.0, "ph": 6.3, "rh_pct": 74.0, "suhu_wc_C": 27.6,
    },
    "Skenario 2 - Lahan Masam & Hara Rendah (Konawe)": {
        "bulan_basah": 6, "bulan_kering": 3, "corg_pct": 1.1, "debu_pct": 20.0,
        "elev_m": 140.0, "hujan_mm": 1850.0, "ktk_cmol": 9.5, "lereng_pct": 8.0,
        "liat_pct": 35.0, "pasir_pct": 45.0, "ph": 4.8, "rh_pct": 80.0, "suhu_wc_C": 26.8,
    },
    "Skenario 3 - Perbukitan Lereng Curam (Kolaka Utara)": {
        "bulan_basah": 7, "bulan_kering": 2, "corg_pct": 1.6, "debu_pct": 22.0,
        "elev_m": 420.0, "hujan_mm": 2300.0, "ktk_cmol": 14.0, "lereng_pct": 24.0,
        "liat_pct": 30.0, "pasir_pct": 48.0, "ph": 5.5, "rh_pct": 83.0, "suhu_wc_C": 25.2,
    },
    "Skenario 4 - Dataran Tinggi & Lereng Ekstrem (Tidak Sesuai)": {
        "bulan_basah": 8, "bulan_kering": 1, "corg_pct": 1.9, "debu_pct": 28.0,
        "elev_m": 820.0, "hujan_mm": 2850.0, "ktk_cmol": 12.0, "lereng_pct": 38.0,
        "liat_pct": 32.0, "pasir_pct": 40.0, "ph": 4.5, "rh_pct": 88.0, "suhu_wc_C": 21.0,
    },
}

st.title("Klasifikasi Kesesuaian Lahan Jambu Mete — Sulawesi Tenggara")
st.caption(
    "Sistem Hibrida: Machine Learning (Random Forest & Decision Tree) + "
    "Sistem Pakar (Forward Chaining & Certainty Factor)"
)

try:
    artefak = inisialisasi_engine()
except Exception as e:
    st.error(f"Gagal memuat artefak model: {e}")
    st.stop()

if artefak.get("warning"):
    st.warning(artefak["warning"])

# Sidebar untuk pemilihan preset uji cepat
with st.sidebar:
    st.header("Preset Data Lahan")
    pilihan_preset = st.selectbox(
        "Pilih contoh skenario wilayah:",
        list(PRESET_SKENARIO.keys()),
    )
    nilai_awal = PRESET_SKENARIO[pilihan_preset]

    st.divider()
    st.markdown("**Informasi Model**")
    st.write(f"- Mode Inferensi: `{artefak['mode']}`")
    st.write(f"- Jumlah Fitur: `{len(artefak['fitur'])} parameter`")
    st.write("- Basis Pengetahuan: `10 Aturan (R1–R10)`")

# Form input 13 parameter biofisik
with st.form("form_parameter_lahan"):
    st.subheader("Input 13 Parameter Biofisik Lahan")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**1. Topografi & Suhu**")
        elev_m = st.number_input("Elevasi (mdpl)", min_value=0.0, max_value=3000.0, value=float(nilai_awal["elev_m"]), step=5.0)
        lereng_pct = st.number_input("Kemiringan Lereng (%)", min_value=0.0, max_value=100.0, value=float(nilai_awal["lereng_pct"]), step=0.5)
        suhu_wc_C = st.number_input("Suhu Rata-rata (°C)", min_value=10.0, max_value=45.0, value=float(nilai_awal["suhu_wc_C"]), step=0.1)

    with col2:
        st.markdown("**2. Iklim & Hidrologi**")
        hujan_mm = st.number_input("Curah Hujan Tahunan (mm)", min_value=0.0, max_value=6000.0, value=float(nilai_awal["hujan_mm"]), step=25.0)
        bulan_basah = st.number_input("Jumlah Bulan Basah", min_value=0, max_value=12, value=int(nilai_awal["bulan_basah"]), step=1)
        bulan_kering = st.number_input("Jumlah Bulan Kering", min_value=0, max_value=12, value=int(nilai_awal["bulan_kering"]), step=1)
        rh_pct = st.number_input("Kelembaban Relatif (%)", min_value=0.0, max_value=100.0, value=float(nilai_awal["rh_pct"]), step=0.5)

    with col3:
        st.markdown("**3. Kimia & Tekstur Tanah**")
        ph = st.number_input("pH Tanah", min_value=2.0, max_value=10.0, value=float(nilai_awal["ph"]), step=0.1)
        ktk_cmol = st.number_input("KTK (cmol/kg)", min_value=0.0, max_value=100.0, value=float(nilai_awal["ktk_cmol"]), step=0.5)
        corg_pct = st.number_input("C-Organik (%)", min_value=0.0, max_value=20.0, value=float(nilai_awal["corg_pct"]), step=0.1)
        pasir_pct = st.number_input("Fraksi Pasir (%)", min_value=0.0, max_value=100.0, value=float(nilai_awal["pasir_pct"]), step=1.0)
        debu_pct = st.number_input("Fraksi Debu (%)", min_value=0.0, max_value=100.0, value=float(nilai_awal["debu_pct"]), step=1.0)
        liat_pct = st.number_input("Fraksi Liat (%)", min_value=0.0, max_value=100.0, value=float(nilai_awal["liat_pct"]), step=1.0)

    tombol_analisis = st.form_submit_button("Analisis Kesesuaian Lahan", type="primary", use_container_width=True)

if tombol_analisis:
    total_tekstur = pasir_pct + debu_pct + liat_pct
    if abs(total_tekstur - 100.0) > 5.0:
        st.warning(
            f"Total fraksi tekstur tanah saat ini {total_tekstur:.1f}% (idealnya mendekati 100%). "
            "Prediksi tetap dijalankan sesuai nilai masukan."
        )

    data_input = {
        "bulan_basah": bulan_basah,
        "bulan_kering": bulan_kering,
        "corg_pct": corg_pct,
        "debu_pct": debu_pct,
        "elev_m": elev_m,
        "hujan_mm": hujan_mm,
        "ktk_cmol": ktk_cmol,
        "lereng_pct": lereng_pct,
        "liat_pct": liat_pct,
        "pasir_pct": pasir_pct,
        "ph": ph,
        "rh_pct": rh_pct,
        "suhu_wc_C": suhu_wc_C,
    }

    hasil = prediksi_kesesuaian_lahan(data_input, artefak)

    st.divider()
    st.subheader("Hasil Evaluasi Kesesuaian Lahan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kelas Utama (Random Forest)", hasil["kelas_rf"], f"{hasil['prob_rf'] * 100:.1f}% keyakinan")
    m2.metric("Sub-Kelas Faktor Pembatas", hasil["sub_kelas"])
    m3.metric("CF Gabungan Sistem Pakar", f"{hasil['cf_gabungan'] * 100:.2f}%")
    m4.metric("Pembanding (Decision Tree)", hasil["kelas_dt"])

    if hasil["kelas_rf"] == "S1":
        st.success(f"**Status: {hasil['deskripsi_kelas']}** — {hasil['rekomendasi_utama']}")
    elif hasil["kelas_rf"] in ("S2", "S3"):
        st.info(f"**Status: {hasil['deskripsi_kelas']} (Sub-kelas {hasil['sub_kelas']})** — {hasil['rekomendasi_utama']}")
    else:
        st.error(f"**Status: {hasil['deskripsi_kelas']}** — {hasil['rekomendasi_utama']}")

    col_kiri, col_kanan = st.columns([1, 1.4])

    with col_kiri:
        st.markdown("**Distribusi Probabilitas Random Forest**")
        df_prob = pd.DataFrame({
            "Kelas": list(hasil["distribusi_prob"].keys()),
            "Probabilitas (%)": [round(v * 100, 2) for v in hasil["distribusi_prob"].values()],
        }).set_index("Kelas")
        st.bar_chart(df_prob)

    with col_kanan:
        st.markdown("**Jejak Inferensi Forward Chaining & Certainty Factor**")
        if hasil["aturan_aktif"]:
            df_aturan = pd.DataFrame(hasil["aturan_aktif"])[
                ["id", "nama", "cf_pakar", "cf_evidence", "cf_rule", "penjelasan"]
            ]
            df_aturan.columns = ["ID", "Nama Aturan", "CF Pakar", "CF Evidence", "CF Rule", "Keterangan"]
            st.dataframe(df_aturan, use_container_width=True, hide_index=True)
        else:
            st.write("Tidak ada faktor pembatas khusus yang terpicu.")
