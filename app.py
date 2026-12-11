"""Prototipe Streamlit deteksi melanoma (BAB III Subbab 3.4.10). Jalankan dari root repo: streamlit run app.py

Hanya tampilan. Semua pemrosesan citra dan prediksi ada di inference.py (tidak diubah di sini).
"""
import html
import json
from pathlib import Path

import streamlit as st

import inference

ROOT = Path(__file__).resolve().parent  # deploy: app.py berada di root repo
INFO = inference.CONFIG  # isi app/model/model_info.json
SUMMARY_PATH = ROOT / "model" / "test_summary.json"  # deploy: salinan outputs/test_eval/test_summary.json
THR = inference.THRESHOLD

DISCLAIMER = (
    "Keluaran ini merupakan hasil model penelitian untuk mendukung skrining awal, <b>bukan diagnosis klinis</b>. "
    "Sistem tidak dapat memastikan bahwa citra yang diunggah adalah citra dermatoskopi. "
    "Konsultasikan kondisi kulit Anda ke tenaga medis."
)


def pct(x):
    """0.53351 -> '53,35%' (format Indonesia, 2 desimal)."""
    return f"{x * 100:.2f}".replace(".", ",") + "%"


def dec(x, n=4):
    return f"{x:.{n}f}".replace(".", ",")


@st.cache_resource
def get_model():
    return inference.load_model()


@st.cache_data
def load_test_summary():
    return json.loads(SUMMARY_PATH.read_text()) if SUMMARY_PATH.exists() else None


CSS = """
<style>
:root { --accent:#0F766E; --accent-soft:#E6F4F2; --ink:#1F2933; --muted:#52606D; --line:#E1E7EE;
        --mel:#9A3412; --mel-soft:#FFF1E6; --mel-bar:#EA8A3C; --non:#115E59; --non-soft:#DDF5F1; --non-bar:#2A9D8F; }
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1180px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }

.app-header { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;
              padding-bottom:1.1rem; margin-bottom:1.4rem; border-bottom:1px solid var(--line); }
.app-title { font-size:1.9rem; font-weight:700; color:var(--ink); margin:0; line-height:1.2; }
.app-sub { color:var(--muted); margin:.35rem 0 0; font-size:1rem; }
.proto-badge { display:inline-flex; align-items:center; gap:.4rem; background:#FFF8E1; color:#7A4F01;
               border:1px solid #F3D98B; border-radius:999px; padding:.35rem .85rem; font-size:.82rem; font-weight:600;
               white-space:nowrap; }

.st-key-upload_card, .st-key-result_card {
    background:#FFFFFF; border:1px solid var(--line); border-radius:16px; padding:1.4rem 1.5rem 1.5rem;
    box-shadow:0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(16,24,40,.06); }
.card-step { font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--accent); margin:0; }
.card-title { font-size:1.2rem; font-weight:700; color:var(--ink); margin:.15rem 0 .2rem; }
.card-note { color:var(--muted); font-size:.92rem; margin:0 0 .6rem; }

.stButton > button { border-radius:10px; padding:.6rem 1rem; font-weight:600; font-size:1rem; }
[data-testid="stFileUploaderDropzone"] { border-radius:12px; background:#F8FAFC; border:1.5px dashed #B8C4D1; }
[data-testid="stImage"] img { border-radius:12px; border:1px solid var(--line); }

.empty-state { text-align:center; padding:2.6rem 1rem 2.2rem; color:var(--muted); }
.empty-icon { width:76px; height:76px; margin:0 auto 1rem; border-radius:50%; background:var(--accent-soft);
              display:flex; align-items:center; justify-content:center; font-size:2rem; }
.empty-title { font-weight:700; color:var(--ink); font-size:1.05rem; margin:0 0 .3rem; }
.empty-state p { margin:.2rem 0; font-size:.93rem; }
.preview-empty { border:1.5px dashed #CBD5E1; border-radius:12px; padding:1.6rem 1rem; text-align:center;
                 color:var(--muted); font-size:.9rem; background:#FAFBFC; }

.res-label { color:var(--muted); font-size:.9rem; font-weight:600; margin:.6rem 0 0; }
.res-prob { font-size:3.1rem; font-weight:800; color:var(--ink); line-height:1.1; margin:.1rem 0 .2rem;
            font-variant-numeric: tabular-nums; }
.badge { display:inline-block; border-radius:999px; padding:.3rem .9rem; font-weight:700; font-size:.95rem; }
.badge.mel { background:var(--mel-soft); color:var(--mel); border:1px solid #F7C9A4; }
.badge.non { background:var(--non-soft); color:var(--non); border:1px solid #A7E3DA; }

.bar-wrap { position:relative; margin:2.1rem 0 .4rem; }
.bar-track { height:14px; border-radius:999px; background:#E7ECF2; overflow:hidden; }
.bar-fill { height:100%; border-radius:999px; }
.bar-fill.mel { background:var(--mel-bar); } .bar-fill.non { background:var(--non-bar); }
.thr-mark { position:absolute; top:-8px; height:30px; border-left:2px dashed #334E68; }
.thr-tag { position:absolute; top:-30px; transform:translateX(-50%); font-size:.76rem; font-weight:600; color:#334E68;
           background:#fff; padding:0 .3rem; white-space:nowrap; }
.bar-scale { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
.res-explain { color:var(--ink); font-size:.97rem; margin:1rem 0 .2rem; }
.res-meta { color:var(--muted); font-size:.85rem; margin:.1rem 0 1rem; }

.disclaimer { background:#F1F5F9; border-left:4px solid #64748B; border-radius:8px; padding:.8rem 1rem;
              color:#334155; font-size:.86rem; line-height:1.5; }
.disclaimer b { color:#1E293B; }

.side-h { font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--accent);
          margin:1.1rem 0 .35rem; }
.kv { display:flex; justify-content:space-between; gap:.6rem; font-size:.88rem; padding:.28rem 0;
      border-bottom:1px solid var(--line); }
.kv span:first-child { color:var(--muted); } .kv span:last-child { color:var(--ink); font-weight:600; text-align:right; }
.side-note { font-size:.82rem; color:var(--muted); line-height:1.45; margin:.5rem 0 0; }

.app-footer { margin-top:2.4rem; padding-top:1rem; border-top:1px solid var(--line); color:var(--muted);
              font-size:.82rem; text-align:center; line-height:1.6; }
/* Streamlit menetapkan ukuran font <p> di markdown; kelas kustom perlu prioritas lebih tinggi */
[data-testid="stMarkdownContainer"] p.app-title { font-size:1.9rem !important; }
[data-testid="stMarkdownContainer"] p.app-sub { font-size:1rem !important; }
[data-testid="stMarkdownContainer"] p.card-step, [data-testid="stMarkdownContainer"] p.side-h { font-size:.78rem !important; }
[data-testid="stMarkdownContainer"] p.card-title { font-size:1.2rem !important; }
[data-testid="stMarkdownContainer"] p.card-note { font-size:.92rem !important; }
[data-testid="stMarkdownContainer"] p.res-label { font-size:.9rem !important; }
[data-testid="stMarkdownContainer"] p.res-prob { font-size:3.1rem !important; line-height:1.1 !important; }
[data-testid="stMarkdownContainer"] p.res-explain { font-size:.97rem !important; line-height:1.5; }
[data-testid="stMarkdownContainer"] p.res-meta { font-size:.85rem !important; }
[data-testid="stMarkdownContainer"] p.side-note { font-size:.82rem !important; line-height:1.45 !important; }
[data-testid="stMarkdownContainer"] .empty-state p { font-size:.93rem !important; }
</style>
"""


def kv(key, value):
    return f'<div class="kv"><span>{key}</span><span>{value}</span></div>'


def render_sidebar():
    with st.sidebar:
        st.markdown("### Tentang Model")
        arch = {"resnet50": "ResNet50"}.get(INFO["MODEL"], INFO["MODEL"])
        resize = (f"sisi pendek {INFO['CROP_RESIZE']} px → center crop {INFO['IMG_SIZE']}×{INFO['IMG_SIZE']}"
                  if INFO["RESIZE"] == "crop" else f"resize langsung {INFO['IMG_SIZE']}×{INFO['IMG_SIZE']}")
        st.markdown(
            '<p class="side-h">Arsitektur</p>'
            + kv("Model", f"{arch}, transfer learning (bobot ImageNet)")
            + kv("Input", f"{INFO['IMG_SIZE']}×{INFO['IMG_SIZE']} piksel")
            + kv("Praproses", resize)
            + kv("TTA", "4 flip (asli, H, V, H+V)" if INFO["TTA"] else "tidak")
            + '<p class="side-h">Ambang keputusan</p>'
            + kv("Threshold", f"{dec(THR)} ({pct(THR)})")
            + f'<p class="side-note">Dipilih pada data validasi: F1 tertinggi di antara threshold dengan sensitivity '
              f'≥ {dec(INFO["MIN_SENSITIVITY"], 2)}. Sensitivity validasi pada threshold ini: '
              f'{dec(INFO["val_tta_selected"]["sensitivity"])}.</p>',
            unsafe_allow_html=True)

        summary = load_test_summary()
        if summary:
            m = summary["prototype"]["metrics"]
            note = ""
            if m["sensitivity_sel"] < INFO["MIN_SENSITIVITY"]:
                note = (f'<p class="side-note">Catatan: sensitivity pada data uji ({dec(m["sensitivity_sel"])}) '
                        f'berada di bawah target validasi ({dec(INFO["MIN_SENSITIVITY"], 2)}).</p>')
            st.markdown(
                f'<p class="side-h">Kinerja pada data uji</p>'
                f'<p class="side-note" style="margin:0 0 .3rem">HAM10000, {summary["n_test"]:_} citra '.replace("_", ".")
                + f'({summary["n_test_melanoma"]} melanoma), dievaluasi satu kali.</p>'
                + kv("PR-AUC", dec(m["pr_auc"])) + kv("ROC-AUC", dec(m["roc_auc"]))
                + kv("Sensitivity", dec(m["sensitivity_sel"])) + kv("Specificity", dec(m["specificity_sel"]))
                + note,
                unsafe_allow_html=True)
        else:
            st.caption("Ringkasan kinerja data uji (outputs/test_eval/test_summary.json) tidak ditemukan.")

        st.markdown(
            '<p class="side-h">Dataset &amp; keterbatasan</p>'
            '<p class="side-note" style="margin-top:0">Dilatih dan diuji pada HAM10000 (citra dermatoskopi). '
            'Data berasal dari satu kumpulan data publik, sehingga kinerja pada citra dari perangkat atau populasi '
            'lain belum diketahui. Prototipe belum dievaluasi oleh tenaga medis.</p>',
            unsafe_allow_html=True)


def render_header():
    st.markdown(
        '<div class="app-header"><div>'
        '<p class="app-title">Skrining Melanoma pada Citra Dermatoskopi</p>'
        '<p class="app-sub">Prototipe penelitian Tugas Akhir — Informatika, Universitas Syiah Kuala</p>'
        '</div><span class="proto-badge">⚠︎ Prototipe Penelitian — Bukan Alat Diagnosis</span></div>',
        unsafe_allow_html=True)


def render_result(prob, label):
    is_mel = label == "Melanoma"
    cls = "mel" if is_mel else "non"
    side = "di atas" if prob >= THR else "di bawah"
    fill = min(max(prob, 0.0), 1.0) * 100
    st.markdown(
        f'<p class="card-step">Langkah 2</p><p class="card-title">Hasil skrining model</p>'
        f'<p class="res-label">Probabilitas melanoma menurut model</p>'
        f'<p class="res-prob">{pct(prob)}</p>'
        f'<span class="badge {cls}">Kelas prediksi: {label}</span>'
        f'<div class="bar-wrap" role="img" aria-label="Probabilitas {pct(prob)}, ambang {pct(THR)}">'
        f'<div class="thr-tag" style="left:{THR * 100:.2f}%">ambang {pct(THR)}</div>'
        f'<div class="thr-mark" style="left:{THR * 100:.2f}%"></div>'
        f'<div class="bar-track"><div class="bar-fill {cls}" style="width:{fill:.2f}%"></div></div></div>'
        f'<div class="bar-scale"><span>0%</span><span>50%</span><span>100%</span></div>'
        f'<p class="res-explain">Probabilitas berada <b>{side}</b> ambang keputusan model ({pct(THR)}), '
        f'sehingga citra diklasifikasikan sebagai <b>{label}</b>.</p>'
        f'<p class="res-meta">Threshold yang dipakai: {dec(THR)} ({pct(THR)}) · rata-rata 4 variasi flip (TTA)</p>'
        f'<div class="disclaimer">{DISCLAIMER}</div>',
        unsafe_allow_html=True)


def render_empty():
    st.markdown(
        '<p class="card-step">Langkah 2</p><p class="card-title">Hasil skrining model</p>'
        '<div class="empty-state"><div class="empty-icon">🔬</div>'
        '<p class="empty-title">Belum ada hasil</p>'
        '<p>Unggah satu citra dermatoskopi, lalu tekan <b>Prediksi</b>.</p>'
        '<p>Probabilitas menurut model dan kelas prediksi akan tampil di sini.</p></div>',
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------- halaman
st.set_page_config(page_title="Skrining Melanoma — Prototipe Penelitian", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
render_sidebar()
render_header()

with st.expander("Cara Penggunaan"):
    st.markdown(
        "1. Unggah **satu** citra dermatoskopi berformat JPG, JPEG, atau PNG.\n"
        "2. Tekan tombol **Prediksi** dan tunggu beberapa detik.\n"
        "3. Baca probabilitas menurut model, kelas prediksi, dan posisinya terhadap ambang keputusan. "
        "Hasil ini bukan pengganti pemeriksaan oleh tenaga medis.")

left, right = st.columns([5, 6], gap="large")

with left:
    with st.container(key="upload_card"):
        st.markdown('<p class="card-step">Langkah 1</p><p class="card-title">Unggah citra</p>'
                    '<p class="card-note">Satu berkas JPG, JPEG, atau PNG.</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Unggah satu citra dermatoskopi", type=["jpg", "jpeg", "png"],
                                    accept_multiple_files=False, label_visibility="collapsed")
        clicked = st.button("Prediksi", type="primary", width="stretch")
        if uploaded is None:
            st.markdown('<div class="preview-empty">Pratinjau citra akan tampil di sini.</div>',
                        unsafe_allow_html=True)
        else:
            data = uploaded.getvalue()
            try:  # hanya untuk pratinjau; berkas tidak valid tidak ditampilkan sebagai citra
                inference.validate_image(data)
                st.image(data, caption=uploaded.name, width="stretch")
            except inference.InvalidImageError:
                st.markdown(f'<div class="preview-empty">Pratinjau tidak tersedia untuk '
                            f'<b>{html.escape(uploaded.name)}</b>.</div>', unsafe_allow_html=True)

with right:
    with st.container(key="result_card"):
        if not clicked:
            render_empty()
        elif uploaded is None:  # PU-03
            st.markdown('<p class="card-step">Langkah 2</p><p class="card-title">Hasil skrining model</p>',
                        unsafe_allow_html=True)
            st.warning("Belum ada berkas. Unggah citra JPG/JPEG/PNG terlebih dahulu, lalu tekan Prediksi.")
        else:
            try:
                inference.validate_image(data)  # PU-02: cek isi berkas sebelum model dijalankan
                with st.spinner("Memproses citra dengan model..."):
                    prob = inference.predict_proba(get_model(), data)
            except inference.InvalidImageError as e:
                st.markdown('<p class="card-step">Langkah 2</p><p class="card-title">Hasil skrining model</p>',
                            unsafe_allow_html=True)
                st.error(f"Berkas tidak dapat diproses: {e} Prediksi tidak dijalankan. "
                         "Unggah citra JPG/JPEG/PNG yang utuh, lalu tekan Prediksi kembali.")
            else:  # PU-01 + PU-05
                render_result(prob, inference.classify(prob))

st.markdown(
    '<div class="app-footer">M. Caesar Aidarus · Program Studi Informatika, Universitas Syiah Kuala · 2026<br>'
    'Prototipe penelitian untuk mendukung skrining awal, bukan diagnosis klinis. '
    'Konsultasikan kondisi kulit ke tenaga medis.</div>',
    unsafe_allow_html=True)
