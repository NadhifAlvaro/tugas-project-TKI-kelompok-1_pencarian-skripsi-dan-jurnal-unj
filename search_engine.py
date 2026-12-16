"""
Mesin pencari skripsi dan jurnal UNJ: pre-processing, inverted index, TF-IDF, BM25, dokumen serupa,
boolean retrieval (AND, OR, NOT), tolerant retrieval (koreksi ejaan dan wildcard), perluasan sinonim,
pembaruan data otomatis, dan (opsional) pencarian makna dengan transformer.
Inverted index dan ranking ditulis sendiri (Python standar). Pustaka luar: Sastrawi (stemming),
pandas, numpy, dan opsional sentence-transformers.
Semua modul ada di berkas ini, berurutan: pembaca query boolean, tolerant retrieval, kamus sinonim,
pencarian makna, lalu mesin pencari.

Aturan data (dibaca setiap aplikasi dimuat atau berkas CSV berubah; dataset utama digabung dengan data/dataset_tambahan*.csv):
  - Baris yang SUDAH punya doc_id dianggap bersih (hanya judul/abstrak kosong yang dibuang).
  - Baris tanpa doc_id dianggap data mentah baru: diberi doc_id lanjutan, lalu dibersihkan (judul kosong, abstrak
    kurang dari 30 kata, abstrak bukan Bahasa Indonesia, dan duplikat dibuang). Berkas CSV tidak diubah.
  - Kata kunci yang kosong diisi otomatis (5 kata TF-IDF dari judul dan abstrak) dan ditandai pada kolom kk_otomatis.
"""
import glob
import hashlib
import heapq
import math
import os
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

FIELDS = ["judul", "kata_kunci", "abstrak"]
DEFAULT_WEIGHTS = {"judul": 2.0, "kata_kunci": 1.0, "abstrak": 1.0}
K1, B = 1.5, 0.75
BOBOT_SINONIM = 0.5          # bobot kata sinonim dibanding kata yang diketik (1.0)
MIN_FREK_KOREKSI = 3         # koreksi ejaan hanya ke kata yang muncul minimal 3 kali di koleksi (hindari kata langka/singkatan)
BATAS_SINONIM_DF = 0.30      # sinonim yang muncul di lebih dari 30% dokumen dianggap terlalu umum dan tidak dipakai
N_KK = 5                     # jumlah kata kunci otomatis
VERSI_PREPROSES = "v1"
# Kata yang dibuang pre-processing karena bentuk dasarnya (hasil stemming) tergolong stopword, misalnya
# "kinerja" -> "kerja", "kemampuan" -> "mampu", "penggunaan" -> "guna". Agar query boolean tetap memuatnya,
# kata-kata itu dicari lewat index tambahan (bentuk aslinya, diberi awalan "~"). "kerja" sendiri juga disertakan.
KEEP_STOP = {"kerja"}

EN_STOP = set("""a an the and or of to in on at for from by with without as is are was were be been being this that
these those it its into than then so such not no can could may might will would should has have had do does did
which who whom whose what when where why how about between among over under also their there here more most
other some any each both only own same very""".split())

ID_KATA = set("""yang dan dengan untuk adalah pada dalam ini dari terhadap atau oleh tidak dapat
akan juga sebagai antara melalui serta sebesar hasil penelitian menunjukkan bahwa karena
tersebut sehingga berdasarkan peneliti siswa mahasiswa metode data""".split())
EN_KATA = set("""the and of is this to in that for was were are with by on as from an be been which
has have not these results study research showed shows based using between students data
method it their can there than also""".split())

EN_KK = set("""a an the and or of to in on at for from by with without as is are was were be been this that these those it its
into than then so such not no can could may might will would should has have had do does did which who what when where
why how about between among over under also their there here more most other some any each both only""".split())
GENERIK = set("""penelitian bertujuan tujuan metode hasil data menunjukkan berdasarkan dilakukan digunakan menggunakan
sampel responden teknik pengumpulan analisis kesimpulan simpulan sebesar adanya terdapat tersebut sebagai
study research results method purpose aim""".split())


# ---------------------------------------------------------------------------------------------------------
# BOOLEAN RETRIEVAL: pembaca query (AND, OR, NOT, kurung, frasa)
# Parser query boolean: AND, OR, NOT, tanda kurung, dan frasa dalam tanda kutip.
#
# Aturan:
#   - Operator hanya AND, OR, NOT dengan HURUF KAPITAL (kata biasa "dan", "atau", "tidak" bukan operator).
#   - Dua kata berdampingan tanpa operator dianggap AND.
#   - Prioritas: NOT, lalu AND, lalu OR. Tanda kurung mengubah urutan.
#   - "frasa dalam kutip" dianggap semua kata di dalamnya harus muncul (indeks belum menyimpan posisi kata).
#
# Pohon hasil parse (tuple):
#   ("term", "kata")        ("and", [node, ...])      ("or", [node, ...])      ("not", node)
# ---------------------------------------------------------------------------------------------------------
OPERATORS = {"AND", "OR", "NOT"}
_TOKEN = re.compile(r'\(|\)|"[^"]*"|[^\s()"]+')


class ParseError(ValueError):
    """Query boolean tidak valid (pesan sudah dalam Bahasa Indonesia)."""


def tokenize(query):
    return _TOKEN.findall(str(query))


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        if not self.t:
            raise ParseError("Query kosong.")
        node = self.or_expr()
        if self.peek() is not None:
            if self.peek() == ")":
                raise ParseError("Ada tanda kurung tutup ')' tanpa pasangan.")
            raise ParseError("Query tidak dapat dibaca mulai dari: " + str(self.peek()))
        return node

    def or_expr(self):
        parts = [self.and_expr()]
        while self.peek() == "OR":
            self.take()
            if self._akhir():
                raise ParseError("Operator OR harus diikuti kata.")
            parts.append(self.and_expr())
        return parts[0] if len(parts) == 1 else ("or", parts)

    def and_expr(self):
        parts = [self.not_expr()]
        while True:
            tok = self.peek()
            if tok == "AND":
                self.take()
                if self._akhir():
                    raise ParseError("Operator AND harus diikuti kata.")
                parts.append(self.not_expr())
            elif tok is not None and tok not in ("OR", ")"):
                parts.append(self.not_expr())          # AND implisit
            else:
                break
        return parts[0] if len(parts) == 1 else ("and", parts)

    def not_expr(self):
        if self.peek() == "NOT":
            self.take()
            if self._akhir():
                raise ParseError("Operator NOT harus diikuti kata.")
            return ("not", self.not_expr())
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok is None:
            raise ParseError("Query berakhir tiba-tiba; ada operator tanpa kata.")
        if tok == "(":
            node = self.or_expr()
            if self.take() != ")":
                raise ParseError("Tanda kurung buka '(' belum ditutup.")
            return node
        if tok in ("AND", "OR"):
            raise ParseError("Operator %s berada di tempat yang salah (butuh kata di sebelah kirinya)." % tok)
        if tok == ")":
            raise ParseError("Ada tanda kurung tutup ')' tanpa pasangan.")
        if tok.startswith('"'):
            kata = re.findall(r"[^\s\"]+", tok)
            if not kata:
                raise ParseError("Frasa dalam kutip kosong.")
            nodes = [("term", k) for k in kata]
            return nodes[0] if len(nodes) == 1 else ("and", nodes)
        return ("term", tok)

    def _akhir(self):
        return self.peek() is None or self.peek() == ")"


def parse_query(query):
    """Parse string query menjadi pohon. Melempar ParseError bila tidak valid."""
    return _Parser(tokenize(query)).parse()


def to_text(node):
    """Tulis ulang pohon sebagai teks berkurung (untuk ditampilkan ke pengguna)."""
    kind = node[0]
    if kind == "term":
        return node[1]
    if kind == "not":
        return "NOT " + to_text(node[1])
    sep = " AND " if kind == "and" else " OR "
    return "(" + sep.join(to_text(n) for n in node[1]) + ")"


# ---------------------------------------------------------------------------------------------------------
# TOLERANT RETRIEVAL: k-gram, jarak edit (koreksi ejaan), wildcard
# Tolerant retrieval (mengikuti bab "tolerant retrieval" Manning dkk., 2008):
#   - indeks k-gram (bigram dengan penanda awal/akhir kata) atas kosakata kata asli,
#   - koreksi ejaan: kandidat dari k-gram (koefisien Jaccard), dipilih dengan jarak edit,
#   - wildcard query (* dan ?), memakai k-gram untuk mempersempit kandidat lalu dicocokkan dengan regex.
# Kosakata yang dipakai adalah kosakata koleksi sendiri (bukan kamus luar).
# ---------------------------------------------------------------------------------------------------------
def kgrams(kata, k=2):
    s = "$" + kata + "$"
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def edit_distance(a, b, batas=None):
    """Jarak Damerau-Levenshtein (pertukaran huruf bersebelahan dihitung 1). Berhenti bila melebihi batas."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > (batas if batas is not None else la + lb):
        return (batas or 0) + 1
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        terkecil = cur[0]
        for j in range(1, lb + 1):
            biaya = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + biaya)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
            terkecil = min(terkecil, cur[j])
        if batas is not None and terkecil > batas:
            return batas + 1
        prev2, prev = prev, cur
    return prev[lb]


class TolerantIndex:
    """Kosakata kata asli + indeks k-gram."""

    def __init__(self, hitungan):
        """hitungan: Counter kata asli -> frekuensi di seluruh koleksi."""
        self.freq = dict(hitungan)
        self.gram = defaultdict(set)
        for w in self.freq:
            for g in kgrams(w):
                self.gram[g].add(w)

    def __contains__(self, kata):
        return kata in self.freq

    # ---------- koreksi ejaan ----------
    def kandidat(self, kata, jaccard_min=0.25):
        gq = kgrams(kata)
        irisan = Counter()
        for g in gq:
            for w in self.gram.get(g, ()):
                irisan[w] += 1
        hasil = []
        for w, n in irisan.items():
            if abs(len(w) - len(kata)) > 2:
                continue
            j = n / (len(gq) + len(kgrams(w)) - n)
            if j >= jaccard_min:
                hasil.append(w)
        return hasil

    def koreksi(self, kata, maks=3, freq_min=1):
        """Daftar saran [(kata, jarak, frekuensi)] diurutkan jarak lalu frekuensi. Kata pendek (<4) tidak dikoreksi."""
        if len(kata) < 4:
            return []
        batas = 1 if len(kata) <= 5 else 2
        saran = []
        for w in self.kandidat(kata):
            if w == kata or self.freq[w] < freq_min:
                continue
            d = edit_distance(kata, w, batas)
            if d <= batas:
                saran.append((w, d, self.freq[w]))
        saran.sort(key=lambda x: (x[1], -x[2], x[0]))
        return saran[:maks]

    # ---------- wildcard ----------
    def wildcard(self, pola, maks=30):
        """Kata di kosakata yang cocok dengan pola (* = sembarang huruf, ? = satu huruf).
        Hasil: (daftar kata terurut frekuensi, apakah dipotong). Melempar ValueError bila pola terlalu umum."""
        pola = pola.lower()
        literal = re.sub(r"[*?]", "", pola)
        if len(literal) < 3:
            raise ValueError("Pola wildcard terlalu umum; sertakan minimal 3 huruf (contoh: motiv*).")
        rx = re.compile("^" + "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pola) + "$")
        # persempit kandidat dengan k-gram dari potongan literal
        himpunan = None
        for potong, awal, akhir in _potongan(pola):
            if not potong:
                continue
            s = ("$" if awal else "") + potong + ("$" if akhir else "")
            for g in {s[i:i + 2] for i in range(len(s) - 1)}:
                cocok = self.gram.get(g, set())
                himpunan = set(cocok) if himpunan is None else himpunan & cocok
        kandidat = himpunan if himpunan is not None else self.freq.keys()
        cocok = [w for w in kandidat if rx.match(w)]
        cocok.sort(key=lambda w: (-self.freq[w], w))
        return cocok[:maks], len(cocok) > maks


def _potongan(pola):
    """Pecah pola menjadi potongan literal: [(teks, di_awal_kata, di_akhir_kata)]."""
    hasil, buf, mulai = [], "", 0
    for i, c in enumerate(pola):
        if c in "*?":
            hasil.append((buf, mulai == 0, False))
            buf, mulai = "", i + 1
        else:
            buf += c
    hasil.append((buf, mulai == 0, True))
    return hasil


# ---------------------------------------------------------------------------------------------------------
# KAMUS SINONIM untuk perluasan query
# Kamus sinonim untuk perluasan query.
#
# Format berkas (data/sinonim.csv dan berkas lain yang namanya diawali "sinonim" di folder data):
#   satu kelompok per baris, anggota dipisah titik koma, baris berawalan # diabaikan.
#   contoh:  siswa;murid;peserta didik;pelajar
#
# Semua berkas sinonim*.csv / sinonim*.txt digabung, sehingga sumber lain dapat ditambahkan tanpa mengubah kode.
# Anggota dipetakan ke bentuk dasarnya (stem) memakai pre-processing yang sama dengan index.
# Sebuah kata query hanya diperluas bila bentuk dasarnya adalah satu kata anggota kelompok
# (anggota bertipe frasa hanya menjadi hasil perluasan, bukan pemicu).
# ---------------------------------------------------------------------------------------------------------
def baca_kelompok(folder):
    kelompok = []
    for path in sorted(glob.glob(os.path.join(folder, "sinonim*.csv")) + glob.glob(os.path.join(folder, "sinonim*.txt"))):
        with open(path, encoding="utf-8-sig") as f:
            for baris in f:
                baris = baris.strip()
                if not baris or baris.startswith("#"):
                    continue
                anggota = [a.strip().lower() for a in baris.split(";") if a.strip()]
                if len(anggota) >= 2:
                    kelompok.append(anggota)
    return kelompok


class Sinonim:
    def __init__(self, folder, preprocess):
        """preprocess: fungsi teks -> daftar stem (dipakai juga oleh index)."""
        self.peta = {}          # tuple stem (satu kata) -> {tuple stem anggota lain: teks asli}
        self.kata = set()       # semua kata yang tertulis di kamus; dianggap kata sah, tidak boleh "dikoreksi" ejaannya
        self.jumlah_kelompok = 0
        for anggota in baca_kelompok(folder):
            for a in anggota:
                self.kata.update(re.findall(r"[a-z]+", a))
            stems = []
            for a in anggota:
                s = tuple(dict.fromkeys(preprocess(a)))         # buang stem kembar, urutan tetap
                kata = re.findall(r"[a-z]+", a)
                if not s:
                    continue                                    # seluruhnya stopword
                if len(kata) > 1 and len(s) < 2:
                    continue                                    # frasa yang menyusut jadi satu kata (mis. "peserta didik" -> "didik") terlalu longgar
                stems.append((a, s))
            if len(stems) < 2:
                continue
            self.jumlah_kelompok += 1
            for a, s in stems:
                if len(s) != 1:
                    continue                        # frasa tidak menjadi pemicu
                tujuan = self.peta.setdefault(s, {})
                for b, t in stems:
                    if t != s:
                        tujuan[t] = b

    def perluasan(self, stem):
        """{tuple stem sinonim: teks asli}. Kosong bila kata tidak punya sinonim."""
        return dict(self.peta.get((stem,), {}))


# ---------------------------------------------------------------------------------------------------------
# PENCARIAN MAKNA (transformer), opsional
# Pencarian makna (transformer) sebagai tambahan di atas BM25 / TF-IDF (hybrid).
#
# Dokumen diubah sekali menjadi vektor (embedding), disimpan di data/embeddings_<model>.npz, dan hanya dokumen baru yang
# dihitung ulang saat data bertambah. Pada saat pencarian, query diubah menjadi vektor lalu dibandingkan dengan kosinus.
#
# Pustaka tambahan (opsional): sentence-transformers. Bila tidak terpasang, fitur ini mati dan aplikasi tetap berjalan.
# Model bawaan bersifat multibahasa (termasuk Bahasa Indonesia). Ganti MODEL_BAWAAN bila ingin mencoba model lain,
# misalnya model khusus Bahasa Indonesia; kualitasnya pada abstrak skripsi perlu diuji dengan query uji Anda sendiri.
# ---------------------------------------------------------------------------------------------------------
MODEL_BAWAAN = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def makna_tersedia():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _hash_teks(teks):
    return hashlib.md5(teks.encode("utf-8")).hexdigest()


class PencarianMakna:
    def __init__(self, folder_data, nama_model=MODEL_BAWAAN, encoder=None):
        """encoder: fungsi daftar_teks -> array (n, dimensi) ter-normalisasi. Bila None, memakai sentence-transformers.
        (Parameter encoder dipakai untuk pengujian tanpa mengunduh model.)"""
        self.nama_model = nama_model
        self._encoder = encoder
        self._model = None
        aman = nama_model.replace("/", "_")
        self.path = os.path.join(folder_data, "embeddings_%s.npz" % aman)
        self.ids = []
        self.vek = np.zeros((0, 1), dtype="float32")
        self.hash_id = {}

    def _encode(self, daftar):
        if self._encoder is not None:
            v = np.asarray(self._encoder(daftar), dtype="float32")
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.nama_model)
            v = self._model.encode(daftar, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
            v = np.asarray(v, dtype="float32")
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return v / n

    def siapkan(self, teks_per_doc):
        """teks_per_doc: {doc_id: teks}. Menghitung vektor hanya untuk dokumen yang belum ada atau isinya berubah.
        Mengembalikan jumlah dokumen yang dihitung ulang."""
        lama = {}
        if os.path.exists(self.path):
            try:
                d = np.load(self.path, allow_pickle=True)
                for i, h, v in zip(d["ids"].tolist(), d["hash"].tolist(), d["vek"]):
                    lama[int(i)] = (h, v)
            except Exception:
                lama = {}
        ids = list(teks_per_doc.keys())
        hashes = {i: _hash_teks(teks_per_doc[i]) for i in ids}
        baru = [i for i in ids if i not in lama or lama[i][0] != hashes[i]]
        vek_baru = {}
        if baru:
            hasil = self._encode([teks_per_doc[i] for i in baru])
            vek_baru = {i: hasil[k] for k, i in enumerate(baru)}
        matriks = np.stack([vek_baru[i] if i in vek_baru else lama[i][1] for i in ids]).astype("float32")
        self.ids, self.vek = ids, matriks
        self.hash_id = hashes
        if baru or not os.path.exists(self.path):
            try:
                np.savez(self.path, ids=np.array(ids), hash=np.array([hashes[i] for i in ids]), vek=matriks)
            except OSError:
                pass
        return len(baru)

    def skor(self, query):
        """{doc_id: kosinus} untuk seluruh dokumen."""
        q = self._encode([query])[0]
        s = self.vek @ q
        return {i: float(x) for i, x in zip(self.ids, s)}


# ---------------------------------------------------------------------------------------------------------
# MESIN PENCARI: inverted index, TF-IDF, BM25, dan SearchEngine
# ---------------------------------------------------------------------------------------------------------
class FieldIndex:
    """Inverted index untuk satu field: term -> {doc_id: tf}."""

    def __init__(self, tokens_by_doc, n_docs):
        self.N = n_docs
        self.postings = defaultdict(dict)
        self.doc_len = {}
        for doc_id, toks in tokens_by_doc.items():
            self.doc_len[doc_id] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term][doc_id] = tf
        self.df = {t: len(p) for t, p in self.postings.items()}
        nonempty = sum(1 for l in self.doc_len.values() if l > 0)
        self.avgdl = sum(self.doc_len.values()) / max(1, nonempty)
        sq = defaultdict(float)
        for term, post in self.postings.items():
            idf = self.idf_tfidf(term)
            for d, tf in post.items():
                w = (1 + math.log10(tf)) * idf
                sq[d] += w * w
        self.norm = {d: math.sqrt(v) for d, v in sq.items()}

    def idf_tfidf(self, term):
        return math.log10(self.N / self.df[term])

    def idf_bm25(self, term):
        df = self.df[term]
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))


def score_tfidf(ix, q_terms, q_weights=None):
    qtf = Counter(t for t in q_terms if t in ix.postings)
    if not qtf:
        return {}
    q_w = {t: (1 + math.log10(c)) * ix.idf_tfidf(t) * (q_weights.get(t, 1.0) if q_weights else 1.0)
           for t, c in qtf.items()}
    q_norm = math.sqrt(sum(w * w for w in q_w.values()))
    if q_norm == 0:
        return {}
    scores = defaultdict(float)
    for t, wq in q_w.items():
        idf = ix.idf_tfidf(t)
        for d, tf in ix.postings[t].items():
            scores[d] += wq * ((1 + math.log10(tf)) * idf)
    return {d: s / (q_norm * ix.norm[d]) for d, s in scores.items() if ix.norm.get(d, 0) > 0}


def score_bm25(ix, q_terms, q_weights=None):
    scores = defaultdict(float)
    for t in set(q_terms):
        if t not in ix.postings:
            continue
        idf = ix.idf_bm25(t) * (q_weights.get(t, 1.0) if q_weights else 1.0)
        for d, tf in ix.postings[t].items():
            denom = tf + K1 * (1 - B + B * ix.doc_len[d] / ix.avgdl)
            scores[d] += idf * tf * (K1 + 1) / denom
    return dict(scores)


SCORERS = {"tfidf": score_tfidf, "bm25": score_bm25}


# ---------------------------------------------------------------------------------------------------------
# Pembacaan dan pembersihan data
# ---------------------------------------------------------------------------------------------------------
def baca_csv(path):
    """Baca CSV dengan pemisah koma atau titik koma (hasil Excel Indonesia) dan encoding yang umum."""
    galat = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                kepala = f.readline()
            sep = ";" if kepala.count(";") > kepala.count(",") else ","
            return pd.read_csv(path, encoding=enc, sep=sep)
        except UnicodeDecodeError as e:
            galat = e
    raise galat


POLA_TAMBAHAN = "dataset_tambahan*.csv"      # berkas dataset tambahan di folder data, digabung otomatis dengan dataset utama


def berkas_tambahan(csv_path):
    folder = os.path.dirname(os.path.abspath(csv_path))
    utama = os.path.abspath(csv_path)
    return [p for p in sorted(glob.glob(os.path.join(folder, POLA_TAMBAHAN))) if os.path.abspath(p) != utama]


def baca_semua_data(csv_path):
    """Baca dataset utama dan semua dataset_tambahan*.csv lalu gabungkan (utama dulu, tambahan urut nama).
    Mengembalikan (DataFrame, [(nama berkas, jumlah baris)], [peringatan]). Berkas tambahan yang rusak dilewati
    dengan peringatan; galat pada berkas utama dibiarkan naik."""
    utama = baca_csv(csv_path)
    utama.columns = [str(c).strip().lower() for c in utama.columns]
    frames, info, peringatan = [utama], [(os.path.basename(csv_path), len(utama))], []
    for p in berkas_tambahan(csv_path):
        nama = os.path.basename(p)
        try:
            d = baca_csv(p)
        except Exception as ex:                                          # noqa: BLE001
            peringatan.append("%s dilewati: tidak bisa dibaca (%s)." % (nama, ex))
            continue
        d.columns = [str(c).strip().lower() for c in d.columns]
        if len(d) == 0:
            info.append((nama, 0))
            continue
        if "judul" not in d.columns or "abstrak" not in d.columns:
            peringatan.append("%s dilewati: kolom judul dan abstrak tidak ditemukan." % nama)
            continue
        frames.append(d)
        info.append((nama, len(d)))
    return pd.concat(frames, ignore_index=True, sort=False), info, peringatan


def tanda_data(csv_path):
    """Tanda yang berubah bila CSV, CSV tambahan, atau berkas sinonim berubah (dipakai aplikasi untuk memuat ulang otomatis)."""
    folder = os.path.dirname(os.path.abspath(csv_path))
    berkas = [csv_path] + berkas_tambahan(csv_path) + sorted(glob.glob(os.path.join(folder, "sinonim*.csv")) + glob.glob(os.path.join(folder, "sinonim*.txt")))
    tanda = []
    for p in berkas:
        try:
            s = os.stat(p)
            tanda.append((os.path.basename(p), s.st_mtime_ns, s.st_size))
        except OSError:
            tanda.append((os.path.basename(p), 0, 0))
    return tuple(tanda)


def _skor_bahasa(teks):
    kata = re.findall(r"[a-z]+", str(teks).lower())
    return sum(k in ID_KATA for k in kata), sum(k in EN_KATA for k in kata)


def _kata_kunci_otomatis(df):
    """Isi kata_kunci yang kosong dengan N_KK kata terpenting (TF-IDF dari judul dan abstrak). Mengembalikan jumlah baris."""
    stop = set(StopWordRemoverFactory().get_stop_words()) | EN_KK | GENERIK

    def tok(teks):
        return [t for t in re.findall(r"[a-z]+", str(teks).lower()) if len(t) > 3 and t not in stop]

    kosong = df["kata_kunci"].str.strip() == ""
    if not kosong.any():
        return 0
    toks = {i: (tok(r.judul), tok(r.abstrak)) for i, r in zip(df.index, df.itertuples())}
    dfc = Counter()
    for tj, ta in toks.values():
        dfc.update(set(tj) | set(ta))
    n = len(df)
    for i in df.index[kosong]:
        tj, ta = toks[i]
        tf = Counter(ta)
        for t in tj:
            tf[t] += 2
        skor = {t: (1 + math.log10(c)) * math.log10(n / dfc[t]) for t, c in tf.items()}
        top = sorted(skor.items(), key=lambda x: (-x[1], x[0]))[:N_KK]
        df.at[i, "kata_kunci"] = ", ".join(t for t, _ in top)
    df.loc[kosong, "kk_otomatis"] = True
    return int(kosong.sum())


def siapkan_data(df):
    """Standarkan dan bersihkan DataFrame. Mengembalikan (df_bersih, laporan)."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for wajib in ("judul", "abstrak"):
        if wajib not in df.columns:
            raise ValueError("Berkas data harus punya kolom '%s'." % wajib)
    for kol in ("kata_kunci", "nama_jurnal", "jenis", "sumber", "url", "id_sumber"):
        if kol not in df.columns:
            df[kol] = ""
    for kol in ("judul", "abstrak", "kata_kunci", "nama_jurnal", "jenis", "sumber", "url"):
        df[kol] = df[kol].fillna("").astype(str).str.strip()
    df["id_sumber"] = df["id_sumber"].fillna("").astype(str)
    if "kk_otomatis" not in df.columns:
        df["kk_otomatis"] = False
    df["kk_otomatis"] = df["kk_otomatis"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)
    df["tahun"] = pd.to_numeric(df["tahun"] if "tahun" in df.columns else 0, errors="coerce").fillna(0).astype(int)

    laporan = {"baris_file": len(df), "dibuang": Counter(), "doc_id_baru": 0, "doc_id_diperbaiki": 0,
               "kata_kunci_otomatis_baru": 0, "peringatan": []}

    # ---- doc_id: baris dengan doc_id dianggap bersih; baris tanpa doc_id dianggap data mentah baru ----
    if "doc_id" in df.columns:
        did = pd.to_numeric(df["doc_id"], errors="coerce")
    else:
        did = pd.Series([float("nan")] * len(df), index=df.index)
    ada = did.notna()
    dupe = ada & did.duplicated(keep="first")
    laporan["doc_id_diperbaiki"] = int(dupe.sum())
    mentah = (~ada) | dupe                      # baris yang diperlakukan sebagai data mentah baru
    terakhir = int(did[ada & ~dupe].max()) if (ada & ~dupe).any() else 0
    baru = []
    for m in mentah:
        if m:
            terakhir += 1
            baru.append(terakhir)
        else:
            baru.append(None)
    df["_mentah"] = mentah.values
    ids = [int(d) if (not m and pd.notna(d)) else n for d, m, n in zip(did, mentah, baru)]
    df["doc_id"] = ids
    laporan["doc_id_baru"] = int(mentah.sum())

    # ---- pembuangan ----
    buang = pd.Series(False, index=df.index)

    def tandai(mask, alasan):
        nonlocal buang
        m = mask & ~buang
        if m.any():
            laporan["dibuang"][alasan] += int(m.sum())
            buang = buang | m

    tandai(df["judul"] == "", "judul kosong")
    tandai(df["abstrak"] == "", "abstrak kosong")
    panjang = df["abstrak"].str.split().str.len().fillna(0)
    tandai(df["_mentah"] & (panjang < 30), "abstrak kurang dari 30 kata")
    skor = df["abstrak"].map(_skor_bahasa)
    tandai(df["_mentah"] & skor.map(lambda s: s[1] > s[0]), "abstrak bukan Bahasa Indonesia")
    punya_url = df["url"] != ""
    tandai(df["_mentah"] & punya_url & df.duplicated("url", keep="first"), "duplikat url")
    tandai(df["_mentah"] & df["judul"].str.lower().duplicated(keep="first"), "duplikat judul")
    n_pendek = int(((~df["_mentah"]) & (~buang) & (panjang < 30)).sum())
    if n_pendek:
        laporan["peringatan"].append("%d baris ber-doc_id punya abstrak kurang dari 30 kata (tetap dipakai)." % n_pendek)
    df = df[~buang].drop(columns=["_mentah"]).reset_index(drop=True)

    laporan["kata_kunci_otomatis_baru"] = _kata_kunci_otomatis(df)
    laporan["dipakai"] = len(df)
    laporan["dibuang"] = dict(laporan["dibuang"])
    return df, laporan


# ---------------------------------------------------------------------------------------------------------
class SearchEngine:
    def __init__(self, csv_path="data/dataset_clean.csv", cache_path="data/tokens_cache.pkl", folder_data=None):
        self.csv_path = csv_path
        self.folder_data = folder_data or os.path.dirname(os.path.abspath(csv_path))
        data_mentah, info_berkas, peringatan = baca_semua_data(csv_path)
        self.df, self.laporan_data = siapkan_data(data_mentah)
        self.laporan_data["berkas"] = info_berkas
        self.laporan_data["peringatan"] = peringatan + self.laporan_data["peringatan"]
        self.df_idx = self.df.set_index("doc_id")
        self.all_ids = set(int(d) for d in self.df["doc_id"])
        self.stemmer = StemmerFactory().create_stemmer()
        self.stopwords = set(StopWordRemoverFactory().get_stop_words()) | EN_STOP
        self._stem_cache = {}
        self.tokens = self._load_tokens(cache_path)
        n = len(self.df)
        self.index = {f: FieldIndex(self.tokens[f], n) for f in FIELDS}
        # index gabungan semua field: dipakai untuk "dokumen serupa" dan untuk pencocokan boolean
        combined = {d: self.tokens["judul"][d] + self.tokens["kata_kunci"][d] + self.tokens["abstrak"][d]
                    for d in self.df["doc_id"]}
        self.combined_tokens = combined
        self.combined_index = FieldIndex(combined, n)
        self.tolerant = TolerantIndex(self._kosakata_asli())
        self._bangun_index_hilang()
        self.sinonim = Sinonim(self.folder_data, self.preprocess_ext)
        self.semantic = None

    # ---------- pre-processing ----------
    def _stem(self, w):
        if w not in self._stem_cache:
            self._stem_cache[w] = self.stemmer.stem(w)
        return self._stem_cache[w]

    def preprocess(self, text):
        text = str(text).lower()
        text = re.sub(r"https?://\S+", " ", text)
        toks = [t for t in re.findall(r"[a-z]+", text) if len(t) > 1 and t not in self.stopwords]
        toks = [self._stem(t) for t in toks]
        return [t for t in toks if len(t) > 1 and t not in self.stopwords]

    def _kata_hilang(self, w):
        """True bila kata isi yang dibuang pre-processing (bentuk dasarnya stopword), atau termasuk KEEP_STOP."""
        if len(w) < 2:
            return False
        if w in KEEP_STOP:
            return True
        return w not in self.stopwords and self._stem(w) in self.stopwords

    def _token_hilang(self, text):
        text = re.sub(r"https?://\S+", " ", str(text).lower())
        return ["~" + w for w in re.findall(r"[a-z]+", text) if self._kata_hilang(w)]

    def _bangun_index_hilang(self):
        n = len(self.df)
        self.lost_tokens = {f: {} for f in FIELDS}
        for row in self.df.itertuples(index=False):
            for f in FIELDS:
                self.lost_tokens[f][row.doc_id] = self._token_hilang(getattr(row, f))
        self.lost_index = {f: FieldIndex(self.lost_tokens[f], n) for f in FIELDS}
        self.lost_combined = FieldIndex({d: sum((self.lost_tokens[f][d] for f in FIELDS), []) for d in self.df["doc_id"]}, n)

    def preprocess_ext(self, text):
        """Seperti preprocess, tetapi kata yang hilang karena stemming dikembalikan dalam bentuk '~kata'."""
        hasil = []
        for w in re.findall(r"[a-z]+", re.sub(r"https?://\S+", " ", str(text).lower())):
            if len(w) < 2:
                continue
            if self._kata_hilang(w):
                if "~" + w in self.lost_combined.postings:
                    hasil.append("~" + w)
                continue
            hasil.extend(self.preprocess(w))
        return hasil

    def _sidik_preproses(self):
        return VERSI_PREPROSES + hashlib.md5("|".join(sorted(self.stopwords)).encode("utf-8")).hexdigest()

    def _load_tokens(self, cache_path):
        """Token per dokumen disimpan dengan sidik isinya: hanya dokumen baru atau yang berubah yang diproses ulang."""
        pp = self._sidik_preproses()
        docs, stem = {}, {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    data = pickle.load(f)
                if data.get("v") == 2 and data.get("pp") == pp:
                    docs, stem = data["docs"], data["stem"]
            except Exception:
                docs, stem = {}, {}
        self._stem_cache.update(stem)
        tokens = {f: {} for f in FIELDS}
        berubah = False
        baru_docs = {}
        for row in self.df.itertuples(index=False):
            h = hashlib.md5("\x1f".join([row.judul, row.kata_kunci, row.abstrak]).encode("utf-8")).hexdigest()
            ent = docs.get(row.doc_id)
            if ent is None or ent["h"] != h:
                ent = {"h": h, "t": {f: self.preprocess(getattr(row, f)) for f in FIELDS}}
                berubah = True
            baru_docs[row.doc_id] = ent
            for f in FIELDS:
                tokens[f][row.doc_id] = ent["t"][f]
        if berubah or len(baru_docs) != len(docs):
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump({"v": 2, "pp": pp, "docs": baru_docs, "stem": self._stem_cache}, f)
            except OSError:
                pass
        return tokens

    def _kosakata_asli(self):
        hitung = Counter()
        for row in self.df.itertuples(index=False):
            for f in FIELDS:
                hitung.update(w for w in re.findall(r"[a-z]+", str(getattr(row, f)).lower())
                              if len(w) >= 3 and (w not in self.stopwords or w in KEEP_STOP))
        return hitung

    # ---------- pencarian lama (dipertahankan; disebut mode "longgar") ----------
    def search(self, query, model="bm25", k=10, weights=None, year_min=None, year_max=None, sumber=None):
        """Pencarian OR seperti versi sebelumnya. Kembalikan list dict hasil."""
        hasil, _ = self.search_ex(query, mode="longgar", model=model, k=k, weights=weights, year_min=year_min,
                                  year_max=year_max, sumber=sumber, toleransi=False, sinonim=False)
        return hasil

    # ---------- pencarian lengkap ----------
    def search_ex(self, query, mode="boolean", model="bm25", k=10, weights=None, year_min=None, year_max=None,
                  sumber=None, toleransi=True, sinonim=True, makna=False, bobot_makna=0.3):
        """Kembalikan (hasil, info). mode: 'boolean' (AND/OR/NOT) atau 'longgar' (OR, perilaku lama)."""
        weights = weights or DEFAULT_WEIGHTS
        info = {"mode": mode, "pohon": "", "koreksi": [], "saran": [], "sinonim": {}, "wildcard": {},
                "diabaikan": [], "galat": None, "jumlah_cocok": 0, "makna": False, "catatan": []}
        ctx = {"toleransi": toleransi, "sinonim": sinonim, "info": info, "positif": {}, "mentah": [], "neg": False}
        kandidat = None                         # himpunan doc_id yang lolos syarat boolean (None = tanpa batas)
        if mode == "boolean":
            try:
                pohon = parse_query(query)
            except ParseError as e:
                info["galat"] = str(e)
                return [], info
            info["pohon"] = to_text(pohon)
            try:
                kandidat = self._eval(pohon, ctx)
                if kandidat is not None and not kandidat and toleransi and info["saran"]:
                    # tidak ada hasil dan ada kata langka yang mungkin salah ketik: ulangi dengan ejaan yang lebih umum
                    for kunci in ("koreksi", "saran", "sinonim", "wildcard", "diabaikan", "catatan"):
                        info[kunci] = type(info[kunci])()
                    ctx = {"toleransi": toleransi, "sinonim": sinonim, "info": info, "positif": {}, "mentah": [],
                           "neg": False, "paksa_saran": True}
                    kandidat = self._eval(pohon, ctx)
                    if info["koreksi"]:
                        info["catatan"].append("Tidak ada hasil untuk ejaan yang diketik; dipakai ejaan yang lebih umum di koleksi.")
            except ValueError as e:
                info["galat"] = str(e)
                return [], info
            if kandidat is None:
                info["galat"] = "Query hanya berisi kata umum (stopword) sehingga tidak ada yang dicari."
                return [], info
            if not ctx["positif"]:
                info["galat"] = "Tambahkan minimal satu kata yang harus muncul (bukan hanya NOT)."
                return [], info
            q_terms, q_w = list(ctx["positif"].keys()), dict(ctx["positif"])
        else:
            try:
                q_terms, q_w = self._query_longgar(query, ctx)
            except ValueError as e:
                info["galat"] = str(e)
                return [], info
            if not q_terms:
                if info["diabaikan"]:
                    info["galat"] = "Query hanya berisi kata umum (stopword) sehingga tidak ada yang dicari."
                return [], info

        # ---- skor leksikal per field ----
        per_field = {}
        for f in FIELDS:
            s = self._skor_field(f, model, q_terms, q_w if (toleransi or sinonim or mode == "boolean") else None)
            mx = max(s.values()) if s else 0
            per_field[f] = {d: v / mx for d, v in s.items()} if mx > 0 else {}
        final = defaultdict(float)
        for f in FIELDS:
            for d, v in per_field[f].items():
                final[d] += weights[f] * v
        final = dict(final)
        if kandidat is not None:
            final = {d: final.get(d, 0.0) for d in kandidat}

        # ---- pencarian makna (hybrid) ----
        sem = None
        if makna and self.semantic is not None:
            teks_q = " ".join(ctx["mentah"]) if ctx["mentah"] else str(query)
            sem = self.semantic.skor(teks_q)
            info["makna"] = True
            if kandidat is None:                          # mode longgar: dokumen berdekatan makna boleh ikut
                n_ekstra = max(3 * k, 30)
                for d, _ in heapq.nlargest(n_ekstra, sem.items(), key=lambda x: x[1]):
                    final.setdefault(d, 0.0)
        # ---- filter tahun dan jenis ----
        if year_min is not None or year_max is not None:
            lo = year_min if year_min is not None else -1
            hi = year_max if year_max is not None else 10 ** 6
            final = {d: s for d, s in final.items() if lo <= self.df_idx.loc[d, "tahun"] <= hi}
        if sumber:
            final = {d: s for d, s in final.items() if self.df_idx.loc[d, "jenis"] in sumber}
        if mode == "longgar" and sem is None:
            final = {d: s for d, s in final.items() if s > 0}
        info["jumlah_cocok"] = len(final)
        if sem is not None and final:
            mx_lex = max(final.values()) or 1.0
            mx_sem = max(max(sem[d], 0.0) for d in final) or 1.0
            a = float(bobot_makna)
            gabung = {d: (1 - a) * (s / mx_lex) + a * (max(sem[d], 0.0) / mx_sem) for d, s in final.items()}
            final_urut = gabung
        else:
            final_urut = final
        top = heapq.nlargest(k, final_urut.items(), key=lambda x: (x[1], -x[0]))
        hasil = [self._row(d, s, {f: per_field[f].get(d, 0.0) for f in FIELDS}) for d, s in top]
        if sem is not None:
            for r in hasil:
                r["skor_makna"] = float(sem[r["doc_id"]])
        return hasil, info

    def _skor_field(self, f, model, q_terms, q_w):
        """Skor satu field: index utama untuk stem biasa, ditambah index kata hilang untuk term berawalan '~'."""
        biasa = [t for t in q_terms if not t.startswith("~")]
        hilang = [t for t in q_terms if t.startswith("~")]
        skor = SCORERS[model](self.index[f], biasa, q_w)
        if hilang:
            tambahan = SCORERS[model](self.lost_index[f], hilang, q_w)
            skor = dict(skor)
            for d, v in tambahan.items():
                skor[d] = skor.get(d, 0.0) + v
        return skor

    # ---------- evaluasi query boolean ----------
    def _docs_dengan(self, stems):
        """Dokumen yang memuat SEMUA stem dalam tuple (di judul, kata kunci, atau abstrak)."""
        daftar = []
        for s in stems:
            post = (self.lost_combined if s.startswith("~") else self.combined_index).postings
            if s not in post:
                return set()
            daftar.append(post[s])
        daftar.sort(key=len)
        hasil = set(daftar[0].keys())
        for p in daftar[1:]:
            hasil &= p.keys()
        return hasil

    def _alternatif(self, mentah, ctx):
        """Daftar alternatif [(tuple stem, bobot)] untuk satu kata query; None bila kata diabaikan (stopword)."""
        info = ctx["info"]
        low = mentah.lower()
        if "*" in low or "?" in low:
            kata, terpotong = self.tolerant.wildcard(low)
            if not kata:
                info["catatan"].append("Pola \"%s\" tidak cocok dengan kata apa pun di koleksi." % mentah)
                return []
            info["wildcard"][mentah] = kata
            if terpotong:
                info["catatan"].append("Pola \"%s\" cocok dengan banyak kata; dipakai %d kata yang paling sering muncul." % (mentah, len(kata)))
            stems = []
            for w in kata:
                s = self._stem(w)
                if s and s not in stems:
                    stems.append(s)
            ctx["mentah"].append(" ".join(kata[:5]))
            return [((s,), 1.0) for s in stems]
        mentah_tok = [t for t in re.findall(r"[a-z]+", low) if len(t) > 1 and (t not in self.stopwords or t in KEEP_STOP)]
        if not mentah_tok:
            info["diabaikan"].append(mentah)
            return None
        post = self.combined_index.postings
        lost = self.lost_combined.postings
        ganti = []
        for t in mentah_tok:
            if not ctx["toleransi"]:
                ganti.append(t)
                continue
            st = self._stem(t)
            frek = self.tolerant.freq.get(t, 0)
            ada = ("~" + t) in lost or st in post
            if ada:
                # kata valid; bila sangat jarang, tawarkan "Maksud Anda" (tidak mengubah pencarian)
                df = self.combined_index.df.get(st, 0) if st in post else self.lost_combined.df.get("~" + t, 0)
                if df <= 2 and frek:
                    calon = [w for w, d, f in self.tolerant.koreksi(t, maks=3) if d == 1 and f >= max(5, 10 * frek)]
                    if calon and ctx.get("paksa_saran"):
                        info["koreksi"].append((t, calon[0]))
                        ganti.append(calon[0])
                        continue
                    if calon:
                        info["saran"].append((t, calon))
                ganti.append(t)
                continue
            if t in self.sinonim.kata:
                ganti.append(t)                 # kata yang ada di kamus sinonim sah walau tidak ada di koleksi
                continue
            saran = self.tolerant.koreksi(t, maks=3, freq_min=MIN_FREK_KOREKSI)
            if saran:
                info["koreksi"].append((t, saran[0][0]))
                ganti.append(saran[0][0])
            else:
                ganti.append(t)
        ctx["mentah"].append(" ".join(ganti))
        utama = tuple(dict.fromkeys(self.preprocess_ext(" ".join(ganti))))
        if not utama:
            info["diabaikan"].append(mentah)
            return None
        alts = [(utama, 1.0)]
        if ctx["sinonim"] and len(utama) == 1:
            for stem_t, teks in self.sinonim.perluasan(utama[0]).items():
                if len(self._docs_dengan(stem_t)) > BATAS_SINONIM_DF * len(self.df):
                    info["catatan"].append("Sinonim \"%s\" tidak dipakai karena terlalu umum." % teks)
                    continue
                alts.append((stem_t, BOBOT_SINONIM))
                info["sinonim"].setdefault(mentah, []).append(teks)
        return alts

    def _eval(self, node, ctx):
        kind = node[0]
        if kind == "term":
            alts = self._alternatif(node[1], ctx)
            if alts is None:
                return None
            docs = set()
            for tup, w in alts:
                docs |= self._docs_dengan(tup)
                if not ctx["neg"]:
                    for s in tup:
                        ctx["positif"][s] = max(ctx["positif"].get(s, 0.0), w)
            return docs
        if kind == "not":
            ctx["neg"] = not ctx["neg"]
            try:
                r = self._eval(node[1], ctx)
            finally:
                ctx["neg"] = not ctx["neg"]
            return None if r is None else self.all_ids - r
        hasil = [self._eval(n, ctx) for n in node[1]]
        hasil = [h for h in hasil if h is not None]
        if not hasil:
            return None
        if kind == "and":
            r = set(hasil[0])
            for h in hasil[1:]:
                r &= h
            return r
        r = set()
        for h in hasil:
            r |= h
        return r

    def _query_longgar(self, query, ctx):
        """Mode longgar (OR): daftar stem query. Tanpa koreksi dan sinonim, sama persis dengan versi sebelumnya."""
        if not ctx["toleransi"] and not ctx["sinonim"]:
            return self.preprocess(query), None
        q_terms, q_w = [], {}
        for mentah in re.findall(r"[^\s()\"]+", str(query)):
            if mentah in ("AND", "OR", "NOT"):
                continue
            alts = self._alternatif(mentah, ctx)
            if not alts:
                continue
            for i, (tup, w) in enumerate(alts):
                for s in tup:
                    if i == 0:
                        q_terms.append(s)
                    elif s not in q_terms:
                        q_terms.append(s)
                    q_w[s] = max(q_w.get(s, 0.0), w)
        return q_terms, q_w

    # ---------- pencarian makna (opsional) ----------
    def aktifkan_makna(self, nama_model=None, encoder=None):
        """Siapkan vektor dokumen untuk pencarian makna. Hanya dokumen baru yang dihitung. Mengembalikan jumlah dihitung."""
        sm = PencarianMakna(self.folder_data, nama_model or MODEL_BAWAAN, encoder=encoder)
        teks = {int(r.doc_id): "%s. %s. %s" % (r.judul, r.kata_kunci, r.abstrak) for r in self.df.itertuples(index=False)}
        n = sm.siapkan(teks)
        self.semantic = sm
        return n

    # ---------- dokumen serupa ----------
    def similar(self, doc_id, k=5):
        """Dokumen serupa: kemiripan kosinus TF-IDF antara dokumen ini dan dokumen lain."""
        toks = self.combined_tokens.get(doc_id, [])
        scores = score_tfidf(self.combined_index, toks)
        scores.pop(doc_id, None)
        top = heapq.nlargest(k, scores.items(), key=lambda x: (x[1], -x[0]))
        return [self._row(d, s, None) for d, s in top]

    def _row(self, d, score, per_field):
        r = self.df_idx.loc[d]
        row = {"doc_id": int(d), "judul": r["judul"], "tahun": int(r["tahun"]), "skor": float(score),
               "url": r["url"], "abstrak": r["abstrak"], "kata_kunci": r["kata_kunci"],
               "jenis": r["jenis"], "sumber": r["sumber"], "nama_jurnal": r["nama_jurnal"],
               "kk_otomatis": bool(r["kk_otomatis"])}
        if per_field is not None:
            row["skor_field"] = per_field
        return row
