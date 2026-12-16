"""
Gabungkan skripsi_raw.csv dan jurnal_raw.csv menjadi dataset_clean.csv (siap dipakai aplikasi pencarian).

    python gabung_dan_bersihkan.py
"""
import argparse

import pandas as pd

import harvest_common as hc

MIN_KATA = 30
URUT = ["doc_id", "judul", "abstrak", "kata_kunci", "tahun", "jenis", "url", "sumber",
        "prodi", "fakultas", "nama_jurnal", "abstrak_en", "bahasa", "id_sumber"]


def non_latin(teks):
    huruf = [c for c in str(teks) if c.isalpha()]
    return 1.0 if not huruf else sum(ord(c) > 0x024F for c in huruf) / len(huruf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skripsi", default="skripsi_raw.csv")
    ap.add_argument("--jurnal", default="jurnal_raw.csv")
    ap.add_argument("--out", default="dataset_clean.csv")
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(a.skripsi), pd.read_csv(a.jurnal)], ignore_index=True).fillna("")
    n0 = len(df)
    for k in ["judul", "abstrak", "abstrak_en", "kata_kunci"]:
        df[k] = df[k].map(hc.rapikan)

    # pisahkan abstrak Indonesia dan Inggris yang menyatu, ambil kata kunci yang menempel di teks
    hasil = df["abstrak"].map(hc.pisah_bahasa)
    df["abstrak_en"] = [en if not lama else lama for (idn, en, kk), lama in zip(hasil, df["abstrak_en"])]
    df["kata_kunci"] = [lama if lama else kk for (idn, en, kk), lama in zip(hasil, df["kata_kunci"])]
    df["abstrak"] = [idn for idn, en, kk in hasil]

    m = (df["judul"] == "") | (df["abstrak"].str.split().str.len() < MIN_KATA)
    print("Judul kosong / abstrak < %d kata dibuang: %d" % (MIN_KATA, m.sum()))
    df = df[~m]
    m = df["abstrak"].map(non_latin) > 0.3
    print("Abstrak non-Latin dibuang:", int(m.sum()))
    df = df[~m]

    n = len(df)
    df["_k"] = df["judul"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df["_len"] = df["abstrak"].str.len()
    df = df.sort_values("_len", ascending=False).drop_duplicates("_k").sort_index().drop(columns=["_k", "_len"])
    print("Judul duplikat dibuang:", n - len(df))

    df["bahasa"] = df["abstrak"].map(hc.detect_lang)
    m = df["bahasa"] != "id"
    print("Abstrak bukan bahasa Indonesia dibuang:", int(m.sum()))
    df = df[~m]
    df["tahun"] = df["tahun"].astype(int)
    df = df.reset_index(drop=True)
    df.insert(0, "doc_id", df.index + 1)          # doc_id unik lintas sumber
    df[URUT].to_csv(a.out, index=False, encoding="utf-8-sig")

    print(f"\nSebelum {n0} -> sesudah {len(df)} dokumen. Tersimpan di {a.out}")
    print("\nPer sumber/jenis:\n", df.groupby(["sumber", "jenis"]).size().to_string())
    print("\nPer tahun:\n", df["tahun"].value_counts().sort_index().to_string())
    print("\nBahasa abstrak:\n", df["bahasa"].value_counts().to_string())
    print("\nKata kunci kosong per sumber:\n", (df["kata_kunci"] == "").groupby(df["sumber"]).sum().to_string())
    print("\nMedian panjang abstrak (kata):", int(df["abstrak"].str.split().str.len().median()))


if __name__ == "__main__":
    main()
