"""Fungsi bersama untuk skrip panen HTML (repositori UNJ dan OJS UNJ)."""
import hashlib
import os
import re
import time

import requests

# ISI dengan email Anda supaya pengelola situs bisa menghubungi bila ada masalah.
KONTAK = "isi-email-anda@contoh.com"
HEADERS = {"User-Agent": f"Tugas-Kuliah-TKI-UNJ (akademik, non-komersial; kontak: {KONTAK})"}
CACHE_DIR = "cache_html"

_session = requests.Session()
_terakhir = [0.0]

ID_STOP = {"yang", "dan", "dengan", "untuk", "adalah", "pada", "dalam", "ini", "dari", "terhadap"}
EN_STOP = {"the", "and", "of", "is", "this", "to", "in", "that", "for", "was"}


class Dilarang(Exception):
    """URL berada di luar jalur yang diizinkan robots.txt."""


def get(url, delay, boleh):
    """Unduh halaman dengan jeda, cache di disk, dan cek jalur. Hasil: teks HTML atau None."""
    if not boleh(url):
        raise Dilarang(url)
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + ".html")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read() or None
    for percobaan in range(3):
        tunggu = delay - (time.time() - _terakhir[0])
        if tunggu > 0:
            time.sleep(tunggu)
        try:
            r = _session.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            print(f"  gagal ({e.__class__.__name__}), mencoba lagi...")
            _terakhir[0] = time.time()
            time.sleep(delay * (percobaan + 1))
            continue
        _terakhir[0] = time.time()
        if r.status_code in (403, 429):
            raise SystemExit(f"Server menolak (HTTP {r.status_code}) pada {url}. Berhenti. "
                             "Tunggu beberapa saat dan periksa kembali ketentuan situs.")
        if not boleh(r.url):
            raise Dilarang(r.url)
        if r.status_code == 200:
            teks = r.content.decode("utf-8", errors="replace")
        elif r.status_code == 404:
            teks = ""
        else:
            time.sleep(delay * (percobaan + 1))
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(teks)
        return teks or None
    return None


def spread_order(n):
    """Urutan indeks 0..n-1 yang tersebar merata (0, tengah, seperempat, ...), bukan berurutan."""
    hasil, ada = [], set()
    step = 1 << max(0, (n - 1).bit_length())
    while step >= 1:
        for i in range(0, n, step):
            if i not in ada:
                ada.add(i)
                hasil.append(i)
        step //= 2
    return hasil


def rapikan(teks):
    return re.sub(r"\s+", " ", str(teks or "").replace("\r", " ")).strip()


def jumlah_kata(teks):
    return len(str(teks or "").split())


def detect_lang(teks):
    kata = re.findall(r"[a-z]+", str(teks).lower())
    i = sum(k in ID_STOP for k in kata)
    e = sum(k in EN_STOP for k in kata)
    return "en" if e > i else "id"


def pilih_abstrak(segmen):
    """Dari beberapa teks abstrak: (abstrak berbahasa Indonesia atau yang pertama, abstrak Inggris)."""
    segmen = [s for s in segmen if s]
    if not segmen:
        return "", ""
    bahasa = [detect_lang(s) for s in segmen]
    utama = next((s for s, b in zip(segmen, bahasa) if b == "id"), segmen[0])
    inggris = next((s for s, b in zip(segmen, bahasa) if b == "en" and s is not utama), "")
    return utama, inggris


# ---- Pemisah bahasa per kalimat (untuk abstrak Indonesia + Inggris yang menyatu) ----
ID_KATA = set("""yang dan dengan untuk adalah pada dalam ini dari terhadap atau oleh tidak dapat
akan juga sebagai antara melalui serta sebesar hasil penelitian menunjukkan bahwa karena
tersebut sehingga berdasarkan peneliti siswa mahasiswa metode data""".split())
EN_KATA = set("""the and of is this to in that for was were are with by on as from an be been which
has have not these results study research showed shows based using between students data
method it their can there than also""".split())
KUNCI_INLINE = re.compile(r"(Kata\s*Kunci|Keywords?)\s*:\s*", re.I)


def _skor(kalimat):
    kata = re.findall(r"[a-z]+", kalimat.lower())
    return sum(k in ID_KATA for k in kata), sum(k in EN_KATA for k in kata)


def pisah_bahasa(teks):
    """(bagian Indonesia, bagian Inggris, kata kunci Indonesia) dari satu blok abstrak."""
    teks = rapikan(teks)
    kunci = ""
    # kata kunci yang menempel di dalam teks: potong dan simpan
    bagian = KUNCI_INLINE.split(teks)
    if len(bagian) > 1:
        teks = bagian[0].strip()
        for i in range(1, len(bagian) - 1, 2):
            isi = re.split(r"(?<=[a-z\)])\s{1,}(?=[A-Z][a-z]+ [a-z]+ [a-z]+ )", bagian[i + 1])[0].strip(" .;")
            if bagian[i].lower().startswith("kata") and not kunci:
                kunci = isi[:200]
    kal = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", teks)
    idn, eng = [], []
    for k in kal:
        i, e = _skor(k)
        (eng if e > i else idn).append(k)
    return " ".join(idn).strip(), " ".join(eng).strip(), kunci
