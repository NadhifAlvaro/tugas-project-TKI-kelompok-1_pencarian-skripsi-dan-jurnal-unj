"""
Panen skripsi dari repositori UNJ (EPrints) lewat halaman HTML.

Jalur yang diakses HANYA:  /view/year/TAHUN.html  dan  /ID/  (halaman record).
Jalur /cgi/ (dilarang robots.txt) tidak pernah dibuka.
Nama penulis, pembimbing, dan email TIDAK disimpan.

Contoh:
    python harvest_repo_html.py --probe 9922          # uji satu record
    python harvest_repo_html.py --probe-tahun 2021    # uji halaman daftar per tahun
    python harvest_repo_html.py                       # panen 600 skripsi
"""
import argparse
import csv
import re
from collections import Counter, deque

from bs4 import BeautifulSoup

import harvest_common as hc

BASE = "http://repository.unj.ac.id"
KOLOM = ["id_sumber", "judul", "abstrak", "abstrak_en", "kata_kunci", "tahun", "jenis", "url",
         "sumber", "prodi", "fakultas", "nama_jurnal"]

BOLEH = re.compile(r"^/(\d+/?|view/year/\d{4}\.html)$")
CITE_BARIS = re.compile(r"(Tim Pembimbing|Advisory Team|Dosen Pembimbing|Pembimbing\s*:)", re.I)
CITE_BARIS2 = re.compile(r"\b(Skripsi|Thesis|Tesis)\b\s*[.,:]\s*(Jakarta|Program Studi|Fakultas|Faculty|Bachelor|Universitas)", re.I)
CITE_INLINE = re.compile(
    r"Skripsi\.\s*.{0,250}?(?:Universitas Negeri Jakarta|State University of Jakarta)"
    r"(?:[,.]?\s*(?:[A-Za-z]+\s+)?(?:19|20)\d{2}\.?|\.)?")
KATA_KUNCI = re.compile(r"^\s*(Kata\s*Kunci|Keywords?)\s*:\s*(.+)$", re.I)


def boleh(url):
    m = re.match(r"^https?://repository\.unj\.ac\.id(/[^?#]*)$", url)
    return bool(m and BOLEH.match(m.group(1)))


def bersihkan_abstrak(mentah):
    """Buang sitasi (memuat nama penulis/pembimbing), pisahkan kata kunci dan abstrak per bahasa."""
    segmen, cur, kw = [], [], {}
    for b in (x.strip() for x in str(mentah).replace("\r", "\n").split("\n")):
        if not b:
            continue
        m = CITE_INLINE.search(b[:700])              # sitasi menempel di depan isi abstrak
        if m and len(b) - m.end() > 40:
            b = b[m.end():].strip()
        elif len(b) < 700 and (CITE_BARIS.search(b) or CITE_BARIS2.search(b)):   # baris sitasi saja
            if cur:
                segmen.append(" ".join(cur))
                cur = []
            continue
        m = KATA_KUNCI.match(b)
        if m:
            kw.setdefault("id" if m.group(1).lower().startswith("kata") else "en", m.group(2))
            continue
        cur.append(b)
    if cur:
        segmen.append(" ".join(cur))
    abstrak, inggris = hc.pilih_abstrak([hc.rapikan(s) for s in segmen])
    kata = kw.get("id") or kw.get("en") or ""
    kata = ", ".join(k.strip(" .") for k in re.split(r"[;,]", kata) if k.strip(" ."))
    return abstrak, inggris, kata


def parse_eprint(html):
    soup = BeautifulSoup(html, "html.parser")

    def meta(nama):
        m = soup.find("meta", attrs={"name": nama})
        return m.get("content", "") if m else ""

    eid = meta("eprints.eprintid")
    if not eid.isdigit():
        return None
    tahun = re.match(r"(\d{4})", meta("eprints.date") or meta("eprints.datestamp"))
    abstrak, inggris, kata = bersihkan_abstrak(meta("eprints.abstract"))
    div = meta("eprints.divisions")
    return {
        "id_sumber": int(eid), "judul": hc.rapikan(meta("eprints.title")),
        "abstrak": abstrak, "abstrak_en": inggris, "kata_kunci": kata,
        "tahun": int(tahun.group(1)) if tahun else 0, "jenis": "Skripsi",
        "url": f"{BASE}/{eid}/", "sumber": "Repositori UNJ",
        "prodi": div.replace("_", " "), "fakultas": hc.rapikan(meta("eprints.department")).title(),
        "nama_jurnal": "",
        "_tipe": meta("eprints.type").lower(),
        "_sarjana": "sarjana" in meta("eprints.citation").lower() or div.lower().startswith("s1"),
    }


def id_dari_halaman_tahun(html):
    soup = BeautifulSoup(html, "html.parser")
    ids = set()
    for a in soup.find_all("a", href=True):
        m = re.match(r"^(?:https?://repository\.unj\.ac\.id)?/(\d+)/?$", a["href"])
        if m:
            ids.add(int(m.group(1)))
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--tahun", type=int, nargs="+", default=list(range(2020, 2027)))
    ap.add_argument("--delay", type=float, default=2.0, help="jeda antar permintaan (detik)")
    ap.add_argument("--maks-request", type=int, default=1800)
    ap.add_argument("--semua-tesis", action="store_true", help="jangan batasi pada skripsi S1")
    ap.add_argument("--out", default="skripsi_raw.csv")
    ap.add_argument("--probe", type=int, help="uji satu record (eprintid), cetak hasil, lalu keluar")
    ap.add_argument("--probe-tahun", type=int, help="uji halaman daftar satu tahun, lalu keluar")
    a = ap.parse_args()
    a.delay = max(a.delay, 1.5)

    if a.probe:
        html = hc.get(f"{BASE}/{a.probe}/", a.delay, boleh)
        r = parse_eprint(html) if html else None
        print(r if r else "Halaman tidak ditemukan atau tidak memuat metadata EPrints.")
        return
    if a.probe_tahun:
        html = hc.get(f"{BASE}/view/year/{a.probe_tahun}.html", a.delay, boleh)
        ids = id_dari_halaman_tahun(html) if html else []
        print(f"Tahun {a.probe_tahun}: {len(ids)} record. Contoh ID: {ids[:5]} ... {ids[-3:]}")
        return

    print(f"Target {a.target} skripsi, tahun {min(a.tahun)}-{max(a.tahun)}, jeda {a.delay} dtk "
          f"(perkiraan minimal {a.target * a.delay / 60:.0f} menit).")
    antrean = {}
    for t in a.tahun:
        html = hc.get(f"{BASE}/view/year/{t}.html", a.delay, boleh)
        ids = id_dari_halaman_tahun(html) if html else []
        antrean[t] = deque(ids[i] for i in hc.spread_order(len(ids)))
        print(f"  tahun {t}: {len(ids)} record")

    hasil, tolak, n_req = [], Counter(), 0
    try:
        while len(hasil) < a.target and any(antrean.values()) and n_req < a.maks_request:
            for t in a.tahun:
                if not antrean[t] or len(hasil) >= a.target:
                    continue
                eid = antrean[t].popleft()
                n_req += 1
                html = hc.get(f"{BASE}/{eid}/", a.delay, boleh)
                r = parse_eprint(html) if html else None
                if r is None:
                    tolak["halaman tidak valid"] += 1
                elif r["_tipe"] != "thesis":
                    tolak["bukan thesis"] += 1
                elif not a.semua_tesis and not r["_sarjana"]:
                    tolak["bukan skripsi S1"] += 1
                elif r["tahun"] < min(a.tahun):
                    tolak["tahun di bawah batas"] += 1
                elif not r["judul"] or hc.jumlah_kata(r["abstrak"]) < 30:
                    tolak["abstrak kosong/pendek"] += 1
                else:
                    hasil.append(r)
                if n_req % 25 == 0:
                    print(f"  {len(hasil)}/{a.target} diterima, {n_req} halaman diperiksa")
    finally:
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=KOLOM, extrasaction="ignore")
            w.writeheader()
            w.writerows(hasil)
        print(f"\nTersimpan {len(hasil)} skripsi di {a.out}")
        print("Per tahun:", dict(sorted(Counter(r["tahun"] for r in hasil).items())))
        print("Ditolak:", dict(tolak))
        if len(hasil) < a.target:
            print("Belum mencapai target. Periksa alasan penolakan, atau tambah --tahun.")


if __name__ == "__main__":
    main()
