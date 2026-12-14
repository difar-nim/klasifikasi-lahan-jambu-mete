from pathlib import Path
import json
import joblib
import pandas as pd

# Mengunci lokasi direktori relatif terhadap file engine.py (folder app/)
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

PATH_DT = MODEL_DIR / "model_dt.joblib"
PATH_RF = MODEL_DIR / "model_rf.joblib"
PATH_JSON = MODEL_DIR / "model_jambumete.json"

FITUR_DEFAULT = [
    "bulan_basah", "bulan_kering", "corg_pct", "debu_pct",
    "elev_m", "hujan_mm", "ktk_cmol", "lereng_pct",
    "liat_pct", "pasir_pct", "ph", "rh_pct", "suhu_wc_C"
]

DESKRIPSI_KELAS = {
    "S1": "Sangat Sesuai (Highly Suitable)",
    "S2": "Cukup Sesuai (Moderately Suitable)",
    "S3": "Sesuai Marginal (Marginally Suitable)",
    "N": "Tidak Sesuai (Not Suitable)",
}


def hitung_cf_combine(cf1: float, cf2: float) -> float:
    """Menggabungkan dua nilai Certainty Factor positif menggunakan rumus MYCIN."""
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1.0 - cf1)
    if cf1 < 0 and cf2 < 0:
        return cf1 + cf2 * (1.0 + cf1)
    denom = 1.0 - min(abs(cf1), abs(cf2))
    return (cf1 + cf2) / denom if denom != 0 else 0.0


def _prediksi_pohon_json(node: dict, data_lahan: dict) -> tuple[str, float]:
    """Fallback inferensi Decision Tree dari JSON jika .joblib gagal dimuat."""
    while "fitur" in node:
        nilai_fitur = float(data_lahan[node["fitur"]])
        node = node["kiri"] if nilai_fitur <= node["threshold"] else node["kanan"]
    distribusi = node.get("distribusi", [1.0])
    total = sum(distribusi) if sum(distribusi) > 0 else 1.0
    prob_max = max(distribusi) / total
    return node["kelas"], float(prob_max)


def muat_model_hibrida() -> dict:
    """Memuat artefak model .joblib dan metadata/fallback dari model_jambumete.json."""
    if not PATH_JSON.exists():
        raise FileNotFoundError(f"Artefak metadata tidak ditemukan: {PATH_JSON}")

    with open(PATH_JSON, "r", encoding="utf-8") as f:
        artefak_json = json.load(f)

    fitur_urut = artefak_json.get("metadata", {}).get("fitur", FITUR_DEFAULT)
    kelas_urut = artefak_json.get("metadata", {}).get("kelas", ["N", "S1", "S2", "S3"])

    model_rf = None
    model_dt = None
    mode_pemuatan = "joblib"
    pesan_warning = None

    try:
        model_rf = joblib.load(PATH_RF)
        model_dt = joblib.load(PATH_DT)
    except Exception as err:
        mode_pemuatan = "json_fallback"
        pesan_warning = f"Pemuatan .joblib beralih ke fallback JSON ({err})"

    return {
        "model_rf": model_rf,
        "model_dt": model_dt,
        "json_data": artefak_json,
        "fitur": fitur_urut,
        "kelas": kelas_urut,
        "mode": mode_pemuatan,
        "warning": pesan_warning,
    }


def mesin_forward_chaining(data_lahan: dict, kelas_ml: str, prob_ml: float) -> tuple[list, list]:
    """
    Menjalankan inferensi Forward Chaining (10 aturan R1-R10) dan menghitung
    Certainty Factor gabungan untuk menentukan sub-kelas & rekomendasi agronomi.
    """
    wm = {
        **data_lahan,
        "kelas_ml": kelas_ml,
        "prob_ml": float(prob_ml),
        "pembatas_erosi_berat": False,
        "pembatas_erosi_sedang": False,
        "pembatas_suhu_elevasi": False,
        "pembatas_kemasaman": False,
        "pembatas_hara_rendah": False,
        "pembatas_kelembaban_tinggi": False,
    }

    basis_aturan = [
        # --- TAHAP 1: DETEKSI FAKTOR PEMBATAS BIOFISIK (R1 - R6) ---
        {
            "id": "R1",
            "nama": "Faktor Pembatas Erosi Berat",
            "kondisi": lambda f: f["lereng_pct"] > 30.0,
            "cf_pakar": 0.92,
            "fakta_baru": {"pembatas_erosi_berat": True},
            "tipe": "pembatas",
            "penjelasan": f"Kemiringan lereng {wm['lereng_pct']:.1f}% (> 30%) berisiko tinggi terhadap erosi dan longsor.",
        },
        {
            "id": "R2",
            "nama": "Faktor Pembatas Erosi Sedang",
            "kondisi": lambda f: 15.0 < f["lereng_pct"] <= 30.0,
            "cf_pakar": 0.85,
            "fakta_baru": {"pembatas_erosi_sedang": True},
            "tipe": "pembatas",
            "penjelasan": f"Kemiringan lereng {wm['lereng_pct']:.1f}% (15–30%) memerlukan konservasi mekanis.",
        },
        {
            "id": "R3",
            "nama": "Faktor Pembatas Suhu & Elevasi",
            "kondisi": lambda f: f["elev_m"] > 700.0 or f["suhu_wc_C"] < 22.5,
            "cf_pakar": 0.90,
            "fakta_baru": {"pembatas_suhu_elevasi": True},
            "tipe": "pembatas",
            "penjelasan": f"Elevasi {wm['elev_m']:.0f} mdpl atau suhu {wm['suhu_wc_C']:.1f}°C menghambat fase pembungaan jambu mete.",
        },
        {
            "id": "R4",
            "nama": "Faktor Pembatas Kemasaman Tanah",
            "kondisi": lambda f: f["ph"] < 5.0,
            "cf_pakar": 0.86,
            "fakta_baru": {"pembatas_kemasaman": True},
            "tipe": "pembatas",
            "penjelasan": f"Tanah bereaksi masam (pH {wm['ph']:.2f} < 5,0) sehingga mengikat unsur hara fosfor (P).",
        },
        {
            "id": "R5",
            "nama": "Faktor Pembatas Retensi & Ketersediaan Hara",
            "kondisi": lambda f: f["ktk_cmol"] < 14.0 or f["corg_pct"] < 2.8,
            "cf_pakar": 0.80,
            "fakta_baru": {"pembatas_hara_rendah": True},
            "tipe": "pembatas",
            "penjelasan": f"KTK ({wm['ktk_cmol']:.1f} cmol/kg) atau C-Organik ({wm['corg_pct']:.2f}%) berada di bawah ambang optimal.",
        },
        {
            "id": "R6",
            "nama": "Faktor Pembatas Kelembaban Tinggi",
            "kondisi": lambda f: f["hujan_mm"] > 2350.0 and f["bulan_kering"] == 0,
            "cf_pakar": 0.84,
            "fakta_baru": {"pembatas_kelembaban_tinggi": True},
            "tipe": "pembatas",
            "penjelasan": f"Curah hujan tinggi ({wm['hujan_mm']:.0f} mm/tahun) tanpa bulan kering meningkatkan risiko penyakit jamur.",
        },
        # --- TAHAP 2: PENENTUAN SUB-KELAS & REKOMENDASI AGRONOMI (R7 - R10) ---
        {
            "id": "R7",
            "nama": "Rekomendasi Lahan Sangat Sesuai (S1)",
            "kondisi": lambda f: (
                f["kelas_ml"] == "S1"
                and not any([
                    f["pembatas_erosi_berat"],
                    f["pembatas_erosi_sedang"],
                    f["pembatas_suhu_elevasi"],
                    f["pembatas_kemasaman"],
                    f["pembatas_hara_rendah"],
                    f["pembatas_kelembaban_tinggi"],
                ])
            ),
            "cf_pakar": 0.94,
            "sub_kelas": "S1",
            "rekomendasi": (
                "Lahan sangat optimal tanpa faktor pembatas signifikan. Lakukan pemeliharaan rutin, "
                "pemupukan NPK berimbang sesuai umur tanaman, dan pengendalian gulma piringan."
            ),
            "tipe": "keputusan",
            "penjelasan": "Seluruh parameter iklim, topografi, dan kesuburan tanah memenuhi syarat optimal jambu mete.",
        },
        {
            "id": "R8",
            "nama": "Rekomendasi Perbaikan Hara & Iklim Mikro (S2/S3-nr)",
            "kondisi": lambda f: (
                f["kelas_ml"] in ("S2", "S3")
                and (f["pembatas_hara_rendah"] or f["pembatas_kelembaban_tinggi"])
            ),
            "cf_pakar": 0.88,
            "sub_kelas": "S2/S3-nr",
            "rekomendasi": (
                "Tambahkan bahan organik/kompos (10–15 kg/lubang tanam) dan pupuk kandang untuk meningkatkan KTK "
                "serta C-Organik, disertai pemangkasan tajuk guna menjaga sirkulasi udara dan menekan kelembaban."
            ),
            "tipe": "keputusan",
            "penjelasan": "Terdapat pembatas ketersediaan hara (nr) atau kelembaban berlebih yang dapat diperbaiki secara agronomis.",
        },
        {
            "id": "R9",
            "nama": "Rekomendasi Konservasi Lereng & Pengapuran (S3-eh/oa)",
            "kondisi": lambda f: (
                f["kelas_ml"] in ("S2", "S3")
                and (f["pembatas_erosi_sedang"] or f["pembatas_kemasaman"])
            ),
            "cf_pakar": 0.87,
            "sub_kelas": "S3-eh/oa",
            "rekomendasi": (
                "Bangun teras bangku/guludan searah garis kontur serta tanam penutup tanah (cover crop) untuk menekan erosi, "
                "dan aplikasikan kapur pertanian/dolomit (1–2 ton/ha) untuk menaikkan pH tanah."
            ),
            "tipe": "keputusan",
            "penjelasan": "Terdapat pembatas bahaya erosi sedang (eh) dan/atau kemasaman tanah (oa) yang memerlukan input pengelolaan.",
        },
        {
            "id": "R10",
            "nama": "Rekomendasi Pembatasan / Konservasi Lahan (N)",
            "kondisi": lambda f: (
                f["kelas_ml"] == "N"
                or f["pembatas_erosi_berat"]
                or f["pembatas_suhu_elevasi"]
            ),
            "cf_pakar": 0.95,
            "sub_kelas": "N",
            "rekomendasi": (
                "Lahan tidak direkomendasikan untuk budidaya jambu mete karena pembatas fisik permanen (lereng curam > 30% "
                "atau suhu/elevasi tidak sesuai). Alihkan pemanfaatan lahan untuk tanaman kehutanan/konservasi."
            ),
            "tipe": "keputusan",
            "penjelasan": "Faktor pembatas berat sulit diperbaiki secara ekonomis dan berisiko menurunkan produktivitas maupun kelestarian lahan.",
        },
    ]

    aturan_aktif = []
    aturan_terpicu_ids = set()
    keputusan_akhir = []

    # Iterasi Forward Chaining hingga tidak ada fakta baru yang ditambahkan
    ada_perubahan = True
    while ada_perubahan:
        ada_perubahan = False
        for aturan in basis_aturan:
            if aturan["id"] in aturan_terpicu_ids:
                continue
            if aturan["kondisi"](wm):
                aturan_terpicu_ids.add(aturan["id"])
                ada_perubahan = True

                cf_rule = round(aturan["cf_pakar"] * wm["prob_ml"], 4)
                catatan_aturan = {
                    "id": aturan["id"],
                    "nama": aturan["nama"],
                    "tipe": aturan["tipe"],
                    "cf_pakar": aturan["cf_pakar"],
                    "cf_evidence": round(wm["prob_ml"], 4),
                    "cf_rule": cf_rule,
                    "penjelasan": aturan["penjelasan"],
                }
                aturan_aktif.append(catatan_aturan)

                if "fakta_baru" in aturan:
                    wm.update(aturan["fakta_baru"])

                if aturan["tipe"] == "keputusan":
                    keputusan_akhir.append({
                        "id_aturan": aturan["id"],
                        "sub_kelas": aturan["sub_kelas"],
                        "rekomendasi": aturan["rekomendasi"],
                        "cf_gabungan": cf_rule,
                    })

    # Hitung CF gabungan keseluruhan dari seluruh aturan yang aktif
    cf_total = 0.0
    for idx, item in enumerate(aturan_aktif):
        cf_total = item["cf_rule"] if idx == 0 else hitung_cf_combine(cf_total, item["cf_rule"])

    # Fallback jika kelas_ml adalah S2/S3 tetapi tidak ada pembatas spesifik R1-R6 yang melewati ambang batas
    if not keputusan_akhir:
        keputusan_akhir.append({
            "id_aturan": "DEFAULT",
            "sub_kelas": kelas_ml,
            "rekomendasi": (
                "Lakukan pemupukan berimbang, pengelolaan drainase kebun, dan pemantauan kesuburan tanah berkala "
                "untuk mempertahankan produktivitas jambu mete."
            ),
            "cf_gabungan": round(prob_ml, 4),
        })
        if cf_total == 0.0:
            cf_total = round(prob_ml, 4)

    # Tambahkan agregasi CF pembatas ke keputusan utama
    for kep in keputusan_akhir:
        kep["cf_gabungan"] = round(hitung_cf_combine(kep["cf_gabungan"], cf_total), 4)

    keputusan_akhir.sort(key=lambda x: x["cf_gabungan"], reverse=True)
    return aturan_aktif, keputusan_akhir


def prediksi_kesesuaian_lahan(data_lahan: dict, artefak: dict) -> dict:
    """Menjalankan prediksi lengkap (Random Forest + Decision Tree + Forward Chaining CF)."""
    fitur_urut = artefak["fitur"]
    df_input = pd.DataFrame([{col: float(data_lahan[col]) for col in fitur_urut}])

    if artefak["mode"] == "joblib" and artefak["model_rf"] is not None:
        model_rf = artefak["model_rf"]
        model_dt = artefak["model_dt"]

        pred_rf = str(model_rf.predict(df_input)[0])
        proba_array = model_rf.predict_proba(df_input)[0]
        kelas_list = [str(c) for c in model_rf.classes_]
        distribusi_prob = {k: float(p) for k, p in zip(kelas_list, proba_array)}
        prob_rf = float(max(proba_array))
        pred_dt = str(model_dt.predict(df_input)[0])
    else:
        tree_rules = artefak["json_data"]["decision_tree_rules"]
        pred_dt, prob_dt = _prediksi_pohon_json(tree_rules, data_lahan)
        pred_rf = pred_dt
        prob_rf = prob_dt
        distribusi_prob = {k: (prob_rf if k == pred_rf else 0.0) for k in artefak["kelas"]}

    aturan_aktif, keputusan_akhir = mesin_forward_chaining(data_lahan, pred_rf, prob_rf)
    utama = keputusan_akhir[0]

    return {
        "kelas_rf": pred_rf,
        "deskripsi_kelas": DESKRIPSI_KELAS.get(pred_rf, pred_rf),
        "prob_rf": prob_rf,
        "distribusi_prob": distribusi_prob,
        "kelas_dt": pred_dt,
        "sub_kelas": utama["sub_kelas"],
        "cf_gabungan": utama["cf_gabungan"],
        "rekomendasi_utama": utama["rekomendasi"],
        "keputusan_akhir": keputusan_akhir,
        "aturan_aktif": aturan_aktif,
        "mode_model": artefak["mode"],
    }
