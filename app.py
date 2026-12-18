# app.py - Aplikasi web klasifikasi bunga edukatif
# Jalankan di terminal (venv aktif):  streamlit run app.py

import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)   # harus sama dengan saat training
AMBANG = 0.55           # ganti dengan nilai ambang final dari notebook (sel 13)

st.set_page_config(page_title="Kenali Bunga Kampus", page_icon="🌸")


# ---------- 1. Muat model, nama kelas, dan knowledge base (sekali saja) ----------
@st.cache_resource
def muat_model():
    return tf.keras.models.load_model("model_bunga.keras")

@st.cache_data
def muat_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

model = muat_model()
class_names = muat_json("class_names.json")
kb = muat_json("knowledge_base.json")


# ---------- 2. Fungsi prediksi ----------
def prediksi(img):
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)   # bentuk (1, 224, 224, 3)
    p = model.predict(arr, verbose=0)[0]
    urut = p.argsort()[::-1]                                  # urut dari yang paling yakin
    return [(class_names[i], float(p[i])) for i in urut]


# ---------- 3. Tampilan ----------
st.title("🌸 Kenali Bunga di Hutan Kampus")
st.write("Foto mahkota bunga dari dekat, lalu sistem akan mengenali jenisnya "
         "dan menampilkan informasi edukatif.")
st.caption("Bunga yang dikenali: Bougenville, Kembang Sepatu, Soka, Melati Jepang, "
           "Kencana Ungu, Tabebuya, Flamboyan")

sumber = st.radio("Ambil gambar dari:", ["Upload foto", "Kamera"], horizontal=True)
if sumber == "Upload foto":
    file = st.file_uploader("Pilih foto bunga", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Arahkan kamera ke mahkota bunga")

if file is None:
    st.stop()

img = Image.open(file)
st.image(img, caption="Foto yang diperiksa", width=400)

hasil = prediksi(img)
label, yakin = hasil[0]
label2, yakin2 = hasil[1]

if yakin < AMBANG:
    st.warning("🌼 **Bunga belum dikenali.** Sistem saat ini hanya mengenali 7 jenis bunga: "
               "bougenville, kembang sepatu, soka, melati jepang, kencana ungu, tabebuya, "
               "dan flamboyan. "
               "Kalau ini salah satunya, coba foto lebih dekat ke mahkota bunga dengan pencahayaan cukup.")
    st.caption(f"Keyakinan tertinggi: {yakin:.0%} (ambang {AMBANG:.0%})")
    st.stop()

info = kb.get(label)
if info is None:
    st.error(f"Kelas '{label}' belum ada di knowledge_base.json")
    st.stop()

# ---------- 4. Hasil + info edukatif ----------
st.success(f"**{info.get('nama_lokal', label)}** (*{info.get('nama_ilmiah', '')}*) — keyakinan {yakin:.0%}")
st.progress(yakin)
st.caption(f"Kemungkinan kedua: {kb.get(label2, {}).get('nama_lokal', label2)} ({yakin2:.0%})")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Identitas", "🌼 Morfologi & Struktur", "🔍 Ciri Pembeda", "🌱 Spesies/Varietas", "💊 Manfaat"])

with tab1:
    st.write(f"**Nama lokal:** {info.get('nama_lokal', '-')}")
    st.write(f"**Nama ilmiah:** *{info.get('nama_ilmiah', '-')}*")
    st.write(f"**Famili:** {info.get('famili', '-')}")
    st.write(f"**Asal:** {info.get('asal', '-')}")
    if info.get("fakta_menarik"):
        st.info(f"💡 **Fakta menarik:** {info['fakta_menarik']}")

with tab2:
    if info.get("deskripsi_morfologi"):
        st.markdown("##### Morfologi tanaman")
        st.write(info["deskripsi_morfologi"])
    if info.get("struktur_mahkota"):
        st.markdown("##### Struktur mahkota")
        st.write(info["struktur_mahkota"])
    diagram = os.path.join("diagram", f"{label}.png")   # opsional: gambar diagram struktur
    if os.path.exists(diagram):
        st.image(diagram, caption="Diagram struktur bunga")
    if info.get("struktur_bunga"):
        st.markdown("##### Bagian-bagian bunga")
        for bagian, isi in info["struktur_bunga"].items():
            st.write(f"**{bagian.replace('_', ' ').capitalize()}:** {isi}")

with tab3:
    st.write(info.get("ciri_pembeda", "-"))

with tab4:
    for s in info.get("spesies_varietas", []):
        st.write(f"- {s}")

with tab5:
    if info.get("manfaat_edukatif"):
        st.markdown("##### Nilai edukatif")
        st.write(info["manfaat_edukatif"])
    st.markdown("##### Manfaat")
    for m in info.get("manfaat", []):
        st.write(f"- {m}")
    st.caption("⚠️ Informasi ini bersifat edukatif, bukan anjuran pengobatan.")

with st.expander("📚 Sumber informasi"):
    for s in info.get("sumber", []):
        st.write(f"- {s}")