"""Antarmuka web (Streamlit). Jalankan:  python -m streamlit run app.py

Semua fitur berjalan otomatis: pencarian Boolean (AND, OR, NOT) yang menyesuaikan dengan cara pengguna mengetik,
koreksi salah ketik dan wildcard, perluasan sinonim, pencarian makna (transformer, bila paketnya terpasang),
dan pembaruan data otomatis (baris baru di data/dataset_clean.csv terdeteksi dan di-index ulang).
"""
import re

import streamlit as st

from search_engine import DEFAULT_WEIGHTS, SearchEngine, makna_tersedia, tanda_data

CSV = "data/dataset_clean.csv"
CACHE = "data/tokens_cache.pkl"
BOBOT_MAKNA = 0.3          # skor akhir = (1 - 0,3) x skor kata + 0,3 x skor makna

st.set_page_config(page_title="Pencarian Skripsi dan Jurnal UNJ", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Memuat data dan membangun index... (pertama kali dengan pencarian makna bisa beberapa menit)",
                   max_entries=1)
def load_engine(tanda):
    # 'tanda' (waktu ubah + ukuran berkas) hanya dipakai sebagai kunci cache: bila CSV atau kamus sinonim berubah,
    # index dibangun ulang otomatis. Vektor makna hanya dihitung untuk dokumen baru.
    engine = SearchEngine(CSV, CACHE)
    engine.makna_galat = None
    if makna_tersedia():
        try:
            engine.aktifkan_makna()
        except Exception as ex:                                          # noqa: BLE001
            engine.makna_galat = str(ex)
    return engine


try:
    engine = load_engine(tanda_data(CSV))
except Exception as ex:                                                  # noqa: BLE001
    st.error(f"Data belum bisa dibaca: {ex}\n\nPeriksa berkas {CSV}: kolom wajib `judul` dan `abstrak`, "
             "dan pastikan berkas tidak sedang disimpan atau dikunci program lain, lalu muat ulang halaman.")
    st.stop()

lap = engine.laporan_data
years = [y for y in sorted(engine.df["tahun"].unique()) if y > 0]
pakai_makna = engine.semantic is not None

st.title("🔎 Pencarian Skripsi dan Jurnal UNJ")

# ---------------- sidebar: pengaturan ----------------
with st.sidebar:
    st.header("Pengaturan")
    model = st.radio("Model ranking", ["bm25", "tfidf"], format_func=lambda m: "BM25" if m == "bm25" else "TF-IDF (kosinus)")
    k = st.slider("Jumlah hasil", 5, 30, 10)
    st.subheader("Bobot field")
    w_judul = st.slider("Judul", 0.0, 5.0, DEFAULT_WEIGHTS["judul"], 0.5)
    w_kk = st.slider("Kata kunci", 0.0, 5.0, DEFAULT_WEIGHTS["kata_kunci"], 0.5)
    w_abs = st.slider("Abstrak", 0.0, 5.0, DEFAULT_WEIGHTS["abstrak"], 0.5)
    st.subheader("Filter jenis dokumen")
    jenis_semua = sorted(j for j in engine.df["jenis"].unique() if j)
    jenis_pilih = st.multiselect("Jenis", jenis_semua, default=jenis_semua)
    st.subheader("Filter tahun")
    if len(years) > 1:
        y_min, y_max = st.select_slider("Rentang tahun", options=years, value=(years[0], years[-1]))
    else:
        y_min = y_max = None

    st.subheader("Data")
    n_tambahan = len(lap["berkas"]) - 1
    st.caption(f"{lap['dipakai']} dokumen dipakai dari {lap['baris_file']} baris di CSV"
               + (f" (dataset utama + {n_tambahan} berkas tambahan)." if n_tambahan > 0 else "."))
    for p_ in lap["peringatan"]:
        st.caption(p_)
    if lap["dibuang"]:
        st.caption("Baris baru yang dibuang: " + "; ".join(f"{v} ({k_})" for k_, v in lap["dibuang"].items()) + ".")
    if st.button("Muat ulang data sekarang"):
        st.cache_resource.clear()
        st.rerun()
    if not pakai_makna:
        if engine.makna_galat:
            st.caption(f"Pencarian makna tidak aktif: {engine.makna_galat}")
        else:
            st.caption("Pencarian makna tidak aktif (paket sentence-transformers belum terpasang).")

weights = {"judul": w_judul, "kata_kunci": w_kk, "abstrak": w_abs}

# ---------------- kotak pencarian ----------------
query = st.text_input("Ketik topik skripsi dan jurnal", key="q",
                      placeholder="contoh: motivasi belajar siswa")

if "similar_to" not in st.session_state:
    st.session_state["similar_to"] = None


def pakai_query(teks):
    st.session_state["q"] = teks


def show_doc(r, prefix, show_fields=True):
    asal = r["jenis"] + (f" | {r['nama_jurnal']}" if r.get("nama_jurnal") else "")
    skor = f"skor: `{r['skor']:.4f}`"
    if "skor_makna" in r:
        skor += f" | makna: `{r['skor_makna']:.2f}`"
    st.markdown(f"**{r['judul']}**  \n*{asal}* | *Tahun {r['tahun']}* | {skor}")
    if show_fields and r.get("skor_field"):
        sf = r["skor_field"]
        st.caption(f"Skor per field (0-1): judul {sf['judul']:.2f} | kata kunci {sf['kata_kunci']:.2f} | abstrak {sf['abstrak']:.2f}")
    with st.expander("Lihat abstrak"):
        st.write(r["abstrak"])
        if r.get("kata_kunci"):
            label = "Kata kunci (otomatis)" if r.get("kk_otomatis") else "Kata kunci"
            st.caption(f"{label}: {r['kata_kunci']}")
        if r.get("url"):
            st.markdown(f"[Buka halaman sumber]({r['url']})")
    if st.button("Dokumen serupa", key=f"{prefix}_{r['doc_id']}"):
        st.session_state["similar_to"] = r["doc_id"]
        st.rerun()


def cari(mode):
    return engine.search_ex(
        query, mode=mode, model=model, k=k, weights=weights, year_min=y_min, year_max=y_max,
        sumber=jenis_pilih if len(jenis_pilih) < len(jenis_semua) else None,
        toleransi=True, sinonim=True, makna=pakai_makna, bobot_makna=BOBOT_MAKNA)


if query.strip():
    # Penyesuaian otomatis: bila pengguna memakai operator (AND, OR, NOT, kurung, kutip), query dibaca persis seperti
    # yang ditulis. Bila hanya mengetik kata biasa, semua kata harus ada (AND); kalau tidak ada dokumen yang memuat
    # semuanya, pencarian dilonggarkan otomatis (salah satu kata cukup) dan hasilnya diberi keterangan.
    eksplisit = bool(re.search(r"\b(AND|OR|NOT)\b|[()\"]", query))
    t_results, info = cari("boolean")
    dilonggarkan = False
    if not t_results and not info["galat"] and not eksplisit:
        t_results, info = cari("longgar")
        dilonggarkan = True

    st.subheader(f"Hasil untuk: \"{query}\"")
    if info["galat"]:
        st.warning(info["galat"])
    else:
        st.caption(f"{info['jumlah_cocok']} dokumen memenuhi syarat; ditampilkan {len(t_results)} teratas.")
    if dilonggarkan and t_results:
        st.info("Tidak ada dokumen yang memuat semua kata. Ditampilkan dokumen yang memuat sebagian kata.")
    if info["mode"] == "boolean" and info["pohon"] and not info["galat"]:
        st.caption("Dibaca sebagai: `" + info["pohon"] + "`")
    for asli, benar in info["koreksi"]:
        st.info(f"Ejaan **{asli}** tidak ditemukan di koleksi; dipakai **{benar}**.")
    for asli, calon in info["saran"]:
        baru = re.sub(r"\b" + re.escape(asli) + r"\b", calon[0], query, flags=re.IGNORECASE)
        st.button(f"Maksud Anda: {baru}?", key="saran_" + asli, on_click=pakai_query, args=(baru,))
    if info["sinonim"]:
        st.caption("Sinonim yang ikut dicari: " + "; ".join(f"{k_} → {', '.join(v[:4])}" for k_, v in info["sinonim"].items()))
    if info["wildcard"]:
        st.caption("Wildcard dicocokkan dengan: " + "; ".join(f"{k_} → {', '.join(v[:8])}{' ...' if len(v) > 8 else ''}"
                                                           for k_, v in info["wildcard"].items()))
    if info["diabaikan"]:
        st.caption("Diabaikan karena kata umum: " + ", ".join(info["diabaikan"]))
    for c in info["catatan"]:
        st.caption(c)

    if not t_results and not info["galat"]:
        st.warning("Tidak ada dokumen yang cocok. Coba kata kunci lain atau periksa ejaan.")
    for i, r in enumerate(t_results, 1):
        st.markdown(f"##### {i}.")
        show_doc(r, "hasil")
        st.divider()

sim_id = st.session_state["similar_to"]
if sim_id is not None and sim_id in engine.df_idx.index:
    base = engine.df_idx.loc[sim_id, "judul"]
    st.subheader(f"Dokumen serupa dengan: {base}")
    for i, r in enumerate(engine.similar(sim_id, k=5), 1):
        st.markdown(f"##### {i}.")
        show_doc(r, "serupa", show_fields=False)
    if st.button("Tutup dokumen serupa"):
        st.session_state["similar_to"] = None
        st.rerun()
