# Mesin Pencari Skripsi dan Jurnal UNJ

Tugas Project mata kuliah Temu Kembali Informasi, Universitas Negeri Jakarta. Topik 1: Pencarian Skripsi dan Jurnal UNJ. Kelompok 1. Dosen: Rauhil Fahmi, S.Kom., M.Sc.

Mesin pencari untuk 1.085 dokumen berbahasa Indonesia tahun 2020 ke atas (697 skripsi dari repositori UNJ dan 388 artikel dari jurnal OJS UNJ). Pre-processing, inverted index, dua model ranking (TF-IDF dan BM25), pencarian Boolean, koreksi ejaan, dan kamus sinonim ditulis sendiri. Pustaka luar hanya untuk stemming (PySastrawi), pengolahan tabel (pandas, numpy), antarmuka (Streamlit), dan, secara opsional, model bahasa untuk pencarian makna (sentence-transformers).

## Fitur
- Pre-processing: case folding, tokenisasi, stopword Indonesia dan Inggris, stemming Sastrawi
- Inverted index per field (judul, kata kunci, abstrak)
- Model ranking TF-IDF (kosinus) dan BM25, dengan bobot per field yang dapat diatur (bawaan 2/1/1)
- Boolean retrieval: operator `AND`, `OR`, `NOT`, kurung, dan `"frasa"`. Kata biasa tanpa operator dibaca sebagai AND (semua kata harus ada). Bila tidak ada dokumen yang memuat semua kata, pencarian dilonggarkan otomatis (salah satu kata cukup)
- Tolerant retrieval: koreksi salah ketik (k-gram dan jarak edit) dan wildcard (`motiv*`, `m?tivasi`)
- Perluasan query dengan kamus sinonim (`data/sinonim.csv`, dapat ditambah)
- Pencarian makna dengan transformer (opsional) yang digabung dengan skor BM25/TF-IDF
- Penambahan dokumen secara otomatis: baris baru di `data/dataset_tambahan.csv` (atau di `data/dataset_clean.csv`) terdeteksi, dibersihkan, dan di-index ulang tanpa menjalankan ulang notebook
- Fitur dokumen serupa berbasis kemiripan kosinus
- Filter tahun dan jenis dokumen (skripsi atau jurnal)
- Antarmuka web yang menampilkan skor total dan skor per field

## Cara menjalankan sistem
Sistem berupa aplikasi web Streamlit yang dijalankan di komputer sendiri. Langkah di bawah ditulis untuk Windows; di Mac/Linux perintahnya sama, kecuali satu baris yang dicatat di langkah 2.

### 1. Persiapan
1. Pastikan Python 3.9 atau lebih baru terpasang. Cek dengan `python --version` (diuji pada Python 3.11 dan 3.13).
2. Unduh proyek: `git clone https://github.com/NadhifAlvaro/tugas-project-TKI-kelompok-1_pencarian-skripsi-dan-jurnal-unj.git`, atau di halaman GitHub klik **Code** lalu **Download ZIP** dan ekstrak.
3. Buka terminal (Command Prompt atau PowerShell) lalu pindah ke folder proyek, yaitu folder yang berisi `app.py` dan folder `data`:
   ```bash
   cd tugas-project-TKI-kelompok-1_pencarian-skripsi-dan-jurnal-unj
   ```
   Aplikasi membaca `data/dataset_clean.csv` dari folder tempat perintah dijalankan, jadi semua perintah berikut harus dijalankan dari folder ini.

### 2. Pasang paket (cukup sekali)
Disarankan memakai virtual environment agar paket tidak bercampur dengan proyek lain:
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```
Paket yang dipasang: pandas, numpy, streamlit, dan PySastrawi (stemming Bahasa Indonesia).

### 3. Jalankan aplikasi
```bash
python -m streamlit run app.py
```
Browser terbuka otomatis di `http://localhost:8501`; bila tidak, buka alamat itu secara manual. Pada jalankan pertama, aplikasi membaca dataset, melakukan pre-processing (termasuk stemming), dan membangun inverted index, sehingga halaman tampil setelah beberapa detik. Hasil pre-processing disimpan di `data/tokens_cache.pkl`, jadi jalankan berikutnya lebih cepat.

### 4. Memakai sistem
1. Ketik topik di kotak **Ketik topik skripsi dan jurnal**, lalu tekan Enter. Contoh: `motivasi belajar siswa`.
2. Hasil tampil berurutan dari yang paling relevan, lengkap dengan skor. Klik **Lihat abstrak** untuk membaca abstrak dan kata kunci, atau **Dokumen serupa** untuk melihat dokumen yang mirip.
3. Di panel kiri (sidebar), pilih model ranking (BM25 atau TF-IDF), jumlah hasil, bobot field (judul, kata kunci, abstrak), serta filter jenis dokumen dan rentang tahun.
4. Koreksi salah ketik, sinonim, dan pencocokan Boolean berjalan otomatis. Kata biasa dibaca sebagai AND; operator dan wildcard dijelaskan di bagian "Cara menulis pencarian" di bawah.

### 5. Menghentikan aplikasi
Tekan `Ctrl + C` di terminal, lalu tutup tab browser. Untuk menjalankan lagi, ulangi langkah 3 (dari folder proyek; bila memakai virtual environment, aktifkan dulu seperti di langkah 2).

### 6. Pencarian makna (opsional)
Fitur ini menambahkan skor kemiripan makna (transformer) di atas BM25/TF-IDF. Pasang paketnya, lalu jalankan ulang aplikasi:
```bash
python -m pip install -r requirements-opsional.txt
```
Pertama kali dipakai, model diunduh (sekitar 470 MB) dan vektor dokumen dihitung, yang bisa memakan beberapa menit. Vektor disimpan di `data/`, sehingga jalankan berikutnya hanya memuat model. Tanpa paket ini, semua fitur lain tetap berjalan dan aplikasi menampilkan keterangan bahwa pencarian makna tidak aktif.

### 7. Masalah yang sering muncul
| Masalah | Penyebab dan cara mengatasi |
|---|---|
| `streamlit` tidak dikenali | Jalankan dengan `python -m streamlit run app.py` |
| `ModuleNotFoundError` | Paket belum terpasang di Python yang dipakai. Ulangi langkah 2 (setelah virtual environment aktif) |
| Port 8501 sedang dipakai | Jalankan dengan port lain: `python -m streamlit run app.py --server.port 8502` |
| Data belum bisa dibaca | Pastikan perintah dijalankan dari folder yang berisi `data/dataset_clean.csv`, berkas punya kolom `judul` dan `abstrak`, dan tidak sedang terkunci program lain (misalnya terbuka di Excel saat disimpan) |
| Pemasangan paket gagal di Windows karena path terlalu panjang | Pasang di virtual environment dengan path pendek, misalnya `python -m venv C:\tki`, lalu jalankan dengan `C:\tki\Scripts\python -m streamlit run app.py` |

## Cara menulis pencarian
| Contoh | Arti |
|---|---|
| `machine learning` | kedua kata harus ada (AND) |
| `guru OR dosen` | salah satu cukup |
| `learning NOT project` | ada "learning", tanpa "project" |
| `(guru OR dosen) AND kinerja` | kurung mengatur urutan (urutan bawaan: NOT, AND, OR) |
| `"machine learning"` | semua kata di dalam tanda kutip harus ada (urutan kata tidak diperiksa) |
| `motiv*`, `m?tivasi` | wildcard: `*` untuk awalan/akhiran apa pun, `?` untuk satu huruf (minimal 3 huruf biasa) |

Operator hanya berlaku bila ditulis dengan huruf kapital; kata `dan`, `atau`, `tidak` biasa tidak dianggap operator.

## Menambah dokumen
Dokumen baru ditambahkan lewat berkas terpisah `data/dataset_tambahan.csv`, sehingga dataset utama (`data/dataset_clean.csv`) tidak perlu disentuh. Berkas ini sudah ada dan hanya berisi judul kolom:

```
judul;abstrak;tahun;jenis;url;nama_jurnal;kata_kunci;sumber
```

1. Buka `data/dataset_tambahan.csv`, tambahkan satu baris per dokumen di bawah judul kolom. Pemisah kolom adalah titik koma (`;`), jadi koma di dalam judul atau abstrak aman. Kolom wajib: `judul` dan `abstrak`. Kolom lain boleh kosong. Tidak perlu mengisi `doc_id`.
2. Simpan. Di komputer sendiri, muat ulang halaman aplikasi. Pada aplikasi yang sudah di-deploy, simpan lewat GitHub (**Commit changes**); aplikasi diperbarui otomatis dalam beberapa menit, atau klik **Reboot app** di *Manage app*.
3. Berkas lain berawalan `dataset_tambahan` (misalnya `dataset_tambahan_2.csv`) juga dibaca dan digabung, sehingga data dari anggota yang berbeda bisa disimpan terpisah.

Aplikasi akan:
- memberi `doc_id` lanjutan,
- membuang baris dengan judul atau abstrak kosong, abstrak kurang dari 30 kata, abstrak bukan Bahasa Indonesia, atau duplikat judul/URL,
- mengisi kata kunci yang kosong secara otomatis (ditandai di kolom `kk_otomatis`),
- melewati berkas tambahan yang rusak atau tidak punya kolom `judul` dan `abstrak`, dengan peringatan di panel kiri,
- membangun ulang index; hanya dokumen baru yang diproses ulang. Berkas CSV tidak diubah oleh aplikasi.

Baris juga masih boleh ditambahkan langsung di `data/dataset_clean.csv` dengan cara yang sama. Penilaian relevansi untuk dokumen baru tetap dilakukan manual.

## Struktur repositori
| Berkas | Isi |
|---|---|
| `app.py` | Antarmuka web Streamlit |
| `search_engine.py` | Pre-processing, inverted index, TF-IDF, BM25, Boolean, tolerant retrieval, sinonim, pencarian makna, dokumen serupa, pembaruan data |
| `data/dataset_clean.csv` | Dataset final (1.085 dokumen) |
| `data/dataset_tambahan.csv` | Tempat menambah dokumen baru (digabung otomatis dengan dataset final; awalnya hanya judul kolom) |
| `data/sinonim.csv` | Kamus sinonim (satu kelompok per baris, dipisah titik koma) |
| `data/queries_uji.csv` | 20 query uji |
| `harvest/` | Skrip pengambilan data (web scraping HTML) dan penggabungan/pembersihan |
| `notebooks/tugas akhir tki kelompok 1.ipynb` | Pembersihan, index, ranking, dan evaluasi (F1-F4) |
| `evaluasi/` | Penilaian relevansi: nilai dua penilai (`nilai_penilai1.csv`, `nilai_penilai2.csv`) dan nilai akhir per pasangan query-dokumen (`qrels.csv`) |

## Data
- Sumber: repositori UNJ (repository.unj.ac.id) dan portal OJS UNJ (journal.unj.ac.id/unj), diambil lewat web scraping halaman HTML.
- Skrip mematuhi `robots.txt`: jeda 2 detik pada repositori dan 5 detik (Crawl-delay) pada OJS, tidak mengakses jalur yang dilarang.
- Nama penulis, pembimbing, dan surel tidak disimpan.
- Kata kunci yang kosong (46,6% dokumen) diisi ekstraksi otomatis dan ditandai pada kolom `kk_otomatis`.

Mengulang pengambilan data (opsional), dari folder `harvest/`:
```bash
python harvest_repo_html.py
python harvest_ojs_html.py
python gabung_dan_bersihkan.py
```
Ganti `KONTAK` di `harvest_common.py` dengan surel Anda sebelum menjalankan.
