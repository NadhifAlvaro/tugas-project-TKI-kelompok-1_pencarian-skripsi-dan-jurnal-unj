"""
Panen artikel jurnal dari OJS UNJ (journal.unj.ac.id) lewat halaman HTML.

Sesuai robots.txt: jeda minimal 5 detik, dan hanya membuka halaman arsip, terbitan, dan artikel.
Jalur /search, /login, /user/, $$$call$$$, /citationstylelanguage/, /notification/, /submission/,
dan /unj/cache/ tidak pernah dibuka. PDF tidak diunduh. Nama penulis tidak disimpan.

Contoh:
    python harvest_ojs_html.py --list-journals
    python harvest_ojs_html.py --probe-terbitan https://journal.unj.ac.id/unj/index.php/japa/issue/view/2674
    python harvest_ojs_html.py --probe-artikel   https://journal.unj.ac.id/unj/index.php/japa/article/view/NNNN
    python harvest_ojs_html.py --journals japa jpd perduli ...    # panen 600 artikel
"""
import argparse
import csv
import random
import re
from collections import Counter
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

import harvest_common as hc

BASE = "https://journal.unj.ac.id/unj/index.php"
CRAWL_DELAY = 5.0   # sesuai robots.txt
KOLOM = ["id_sumber", "judul", "abstrak", "abstrak_en", "kata_kunci", "tahun", "jenis", "url",
         "sumber", "prodi", "fakultas", "nama_jurnal"]
DILARANG = re.compile(
    r"/unj/index\.php/[^/]+/(search|login|user|citationstylelanguage|notification|submission)(/|\?|$)"
    r"|\$\$\$call\$\$\$|/unj/cache/")
URL_ARTIKEL = re.compile(r"/article/view/(\d+)/?$")


def boleh(url):
    p = urlparse(url)
    return p.netloc == "journal.unj.ac.id" and p.path.startswith("/unj/") and not DILARANG.search(url)


def parse_arsip(html, url):
    """Hasil: ([(url_terbitan, tahun atau None)], url_halaman_berikutnya atau None)."""
    soup = BeautifulSoup(html, "html.parser")
    terbitan = []
    for li in soup.select("ul.issues_archive li"):
        a = li.select_one("a.title") or li.find("a", href=re.compile(r"/issue/view/"))
        if not a:
            continue
        seri = li.select_one(".series")
        th = re.search(r"\((\d{4})\)", seri.get_text()) if seri else None
        terbitan.append((urljoin(url, a["href"]), int(th.group(1)) if th else None))
    nxt = soup.select_one(".cmp_pagination a.next")
    return terbitan, (urljoin(url, nxt["href"]) if nxt else None)


def parse_terbitan(html, url):
    soup = BeautifulSoup(html, "html.parser")
    hasil = []
    for a in soup.find_all("a", href=True):
        u = urljoin(url, a["href"])
        if URL_ARTIKEL.search(u) and boleh(u) and u not in hasil:
            hasil.append(u)
    return hasil


def parse_artikel(html, url):
    soup = BeautifulSoup(html, "html.parser")

    def metas(nama):
        return soup.find_all("meta", attrs={"name": nama})

    def meta1(*namas):
        for n in namas:
            for m in metas(n):
                if m.get("content", "").strip():
                    return m["content"].strip()
        return ""

    judul = meta1("citation_title", "DC.Title")
    if not judul:
        h1 = soup.select_one("h1.page_title")
        judul = h1.get_text() if h1 else ""

    abstrak_list = [hc.rapikan(m.get("content", "")) for m in metas("DC.Description")]
    if not any(abstrak_list):
        sec = soup.select_one("section.item.abstract")
        if sec:
            abstrak_list = [hc.rapikan(re.sub(r"^\s*Abstract\s*", "", sec.get_text(" "), flags=re.I))]
    abstrak, inggris = hc.pilih_abstrak(abstrak_list)

    kw = {}
    for m in metas("citation_keywords"):
        lang = (m.get("xml:lang") or "?").lower()[:2]
        kw.setdefault(lang, []).append(m.get("content", "").strip(" ."))
    if not kw:
        for s in soup.select("section.item.keywords .value"):
            kw.setdefault("?", []).extend(k.strip(" .") for k in re.split(r"[;,]", s.get_text()) if k.strip(" ."))
    pilih = kw.get("id") or kw.get("in") or next(iter(kw.values()), [])
    kata_kunci = ", ".join(k for k in pilih if k)

    tgl = meta1("citation_publication_date", "DC.Date.issued", "citation_date")
    th = re.match(r"(\d{4})", tgl)
    m_id = URL_ARTIKEL.search(url)
    return {
        "id_sumber": int(m_id.group(1)) if m_id else 0, "judul": hc.rapikan(judul),
        "abstrak": abstrak, "abstrak_en": inggris, "kata_kunci": kata_kunci,
        "tahun": int(th.group(1)) if th else 0, "jenis": "Jurnal",
        "url": meta1("citation_abstract_html_url") or url, "sumber": "OJS UNJ",
        "prodi": "", "fakultas": "", "nama_jurnal": hc.rapikan(meta1("citation_journal_title")),
    }


def artikel_dari_jurnal(kode, min_year, delay, per_terbitan):
    """Generator URL artikel satu jurnal. Putaran 1: maksimal `per_terbitan` artikel dari tiap terbitan
    (terbitan dipilih tersebar merata antar tahun). Putaran 2: sisa artikel (dari halaman yang sudah di-cache)."""
    url, terbitan = f"{BASE}/{kode}/issue/archive", []
    for _ in range(30):                      # batas halaman arsip
        html = hc.get(url, delay, boleh)
        if not html:
            break
        iss, url = parse_arsip(html, url)
        terbitan += iss
        if not url:
            break
    terbitan = [u for u, th in terbitan if th is None or th >= min_year]
    print(f"  [{kode}] {len(terbitan)} terbitan memenuhi syarat tahun")
    sisa = []
    for i in hc.spread_order(len(terbitan)):
        html = hc.get(terbitan[i], delay, boleh)
        urls = parse_terbitan(html, terbitan[i]) if html else []
        random.Random(i).shuffle(urls)
        yield from urls[:per_terbitan]
        sisa += urls[per_terbitan:]
    yield from sisa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journals", nargs="+", help="kode jurnal (bagian URL setelah index.php/)")
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--min-year", type=int, default=2020)
    ap.add_argument("--delay", type=float, default=CRAWL_DELAY)
    ap.add_argument("--per-terbitan", type=int, default=4, help="maks artikel per terbitan pada putaran pertama")
    ap.add_argument("--maks-request", type=int, default=1500)
    ap.add_argument("--out", default="jurnal_raw.csv")
    ap.add_argument("--list-journals", action="store_true")
    ap.add_argument("--probe-terbitan", help="uji satu URL terbitan")
    ap.add_argument("--probe-artikel", help="uji satu URL artikel")
    a = ap.parse_args()
    a.delay = max(a.delay, CRAWL_DELAY)

    if a.list_journals:
        html = hc.get(f"{BASE}/index", a.delay, boleh)
        soup = BeautifulSoup(html or "", "html.parser")
        ada = {}
        for l in soup.find_all("a", href=True):
            m = re.match(r"^https?://journal\.unj\.ac\.id/unj/index\.php/([A-Za-z0-9_-]+)/?(?:index)?$", l["href"])
            if m and m.group(1) != "index":
                ada.setdefault(m.group(1), hc.rapikan(l.get_text()))
        for k, v in sorted(ada.items()):
            print(f"{k:20s} {v}")
        print(f"\n{len(ada)} kode ditemukan. Tidak semua tautan adalah jurnal; periksa dengan membuka alamatnya.")
        return
    if a.probe_terbitan:
        html = hc.get(a.probe_terbitan, a.delay, boleh)
        urls = parse_terbitan(html, a.probe_terbitan) if html else []
        print(f"{len(urls)} artikel ditemukan. Contoh:", *urls[:3], sep="\n  ")
        return
    if a.probe_artikel:
        html = hc.get(a.probe_artikel, a.delay, boleh)
        r = parse_artikel(html, a.probe_artikel) if html else None
        print(r if r else "Halaman tidak ditemukan.")
        return
    if not a.journals:
        ap.error("isi --journals dengan kode jurnal (lihat --list-journals)")

    print(f"Target {a.target} artikel dari {len(a.journals)} jurnal, jeda {a.delay} dtk "
          f"(perkiraan minimal {a.target * a.delay / 60:.0f} menit).")
    gens = {k: artikel_dari_jurnal(k, a.min_year, a.delay, a.per_terbitan) for k in a.journals}
    hasil, tolak, per_jurnal, lihat, n_req = [], Counter(), Counter(), set(), 0
    try:
        while len(hasil) < a.target and gens and n_req < a.maks_request:
            for k in list(gens):
                if len(hasil) >= a.target:
                    break
                try:
                    url = next(gens[k])
                except StopIteration:
                    del gens[k]
                    print(f"  [{k}] habis")
                    continue
                if url in lihat:
                    continue
                lihat.add(url)
                n_req += 1
                html = hc.get(url, a.delay, boleh)
                r = parse_artikel(html, url) if html else None
                if r is None or not r["judul"]:
                    tolak["halaman tidak valid"] += 1
                elif r["tahun"] < a.min_year:
                    tolak["tahun di bawah batas / tanpa tahun"] += 1
                elif hc.jumlah_kata(r["abstrak"]) < 30:
                    tolak["abstrak kosong/pendek"] += 1
                else:
                    if not r["nama_jurnal"]:
                        r["nama_jurnal"] = k
                    hasil.append(r)
                    per_jurnal[k] += 1
                if n_req % 25 == 0:
                    print(f"  {len(hasil)}/{a.target} diterima, {n_req} artikel diperiksa")
    finally:
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=KOLOM, extrasaction="ignore")
            w.writeheader()
            w.writerows(hasil)
        print(f"\nTersimpan {len(hasil)} artikel di {a.out}")
        print("Per jurnal:", dict(per_jurnal))
        print("Per tahun:", dict(sorted(Counter(r["tahun"] for r in hasil).items())))
        print("Ditolak:", dict(tolak))
        if len(hasil) < a.target:
            print("Belum mencapai target. Tambahkan kode jurnal pada --journals lalu jalankan ulang "
                  "(halaman yang sudah diunduh tidak diunduh lagi).")


if __name__ == "__main__":
    main()
