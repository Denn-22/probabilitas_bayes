# BAGIAN 1 - KASUS 1: Skrining TBC (Teorema Bayes + Confusion Matrix)
def bayes_posterior(prior, sensitivitas, fpr):
    """P(S|+) = P(+|S).P(S) / P(+), dengan P(+) = P(+|S).P(S) + P(+|H).P(H)."""
    evidence = sensitivitas * prior + fpr * (1 - prior)   # P(+)
    posterior = (sensitivitas * prior) / evidence          # P(S|+)
    return posterior, evidence


def hitung_confusion_matrix(total, prior, sensitivitas, fpr):
    """Dekomposisi populasi menjadi TP, FN, FP, TN."""
    sakit = round(total * prior)
    sehat = total - sakit
    tp = round(sakit * sensitivitas)
    fn = sakit - tp
    fp = round(sehat * fpr)
    tn = sehat - fp
    return sakit, sehat, tp, fn, fp, tn


def hitung_metrik(tp, fn, fp, tn):
    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    npv = tn / (tn + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "NPV": npv,
        "F1-Score": f1,
    }


def laporan_kasus1(nama, total, prior, sensitivitas, fpr):
    sakit, sehat, tp, fn, fp, tn = hitung_confusion_matrix(
        total, prior, sensitivitas, fpr
    )
    posterior, evidence = bayes_posterior(prior, sensitivitas, fpr)
    metrik = hitung_metrik(tp, fn, fp, tn)

    print("=" * 62)
    print(f"KASUS 1 - {nama}")
    print("=" * 62)
    print(f"Total pasien : {total}")
    print(f"Prior P(S)   : {prior:.0%} | Sensitivitas: {sensitivitas:.0%} "
          f"| FPR: {fpr:.0%}")
    print(f"Pasien sakit (S) = {sakit} | Pasien sehat (H) = {sehat}")
    print()
    print("Confusion Matrix:")
    print(f"{'':<16}{'Pred +':>10}{'Pred -':>10}{'Total':>10}")
    print(f"{'Aktual Sakit':<16}{tp:>10}{fn:>10}{tp + fn:>10}")
    print(f"{'Aktual Sehat':<16}{fp:>10}{tn:>10}{fp + tn:>10}")
    print(f"{'Total':<16}{tp + fp:>10}{fn + tn:>10}{total:>10}")
    print()
    print(f"Evidence P(+)        = {evidence:.4f}")
    print(f"Posterior P(S | +)   = {posterior:.4f} ({posterior:.2%})")
    print(f"Cek TP/(TP+FP)       = {tp / (tp + fp):.4f} "
          f"-> sama dengan Precision: "
          f"{abs(posterior - metrik['Precision']) < 1e-12}")
    print()
    for k, v in metrik.items():
        print(f"{k:<12}: {v:.4f} ({v:.2%})")
    print()

# BAGIAN 2 - KASUS 2: Naive Bayes Tifus vs Infeksi Virus
JUMLAH = {"Tifus": 60, "Infeksi Virus": 140}
GEJALA_YA = {                      # jumlah pasien yang mengalami gejala
    "Demam Sore-Malam": {"Tifus": 48, "Infeksi Virus": 28},
    "Lidah Kotor":      {"Tifus": 42, "Infeksi Virus": 14},
    "Mual/Nyeri Perut": {"Tifus": 36, "Infeksi Virus": 70},
}


def likelihood(gejala, kelas, nilai_ya):
    p_ya = GEJALA_YA[gejala][kelas] / JUMLAH[kelas]
    return p_ya if nilai_ya else 1 - p_ya      # aturan komplemen


def naive_bayes(pasien):
    total = sum(JUMLAH.values())
    skor = {}
    for kelas in JUMLAH:
        s = JUMLAH[kelas] / total                  # prior
        for gejala, ya in pasien.items():
            s *= likelihood(gejala, kelas, ya)
        skor[kelas] = s
    evidence = sum(skor.values())                  # P(X)
    posterior = {k: v / evidence for k, v in skor.items()}
    keputusan = max(posterior, key=posterior.get)
    return skor, evidence, posterior, keputusan


def laporan_kasus2(nama, pasien):
    skor, evidence, posterior, keputusan = naive_bayes(pasien)
    print("-" * 62)
    print(f"{nama}")
    print("-" * 62)
    for g, ya in pasien.items():
        print(f"  {g:<18}: {'Ya' if ya else 'Tidak'}")
    print()
    for k in skor:
        print(f"  {'Skor ' + k:<26}: {skor[k]:.4f}")
    print(f"  {'Evidence P(X)':<26}: {evidence:.4f}")
    for k in posterior:
        label = f"P({k} | X)"
        print(f"  {label:<26}: {posterior[k]:.4f} ({posterior[k]:.2%})")
    print(f"  >> KESIMPULAN DIAGNOSIS: {keputusan.upper()}")
    print()

# PROGRAM UTAMA
if __name__ == "__main__":
    # Kasus 1a: Klinik Umum (prevalensi 5%)
    laporan_kasus1("Klinik Umum (prevalensi 5%)", 2000, 0.05, 0.90, 0.10)
    # Kasus 1b: Puskesmas Daerah Endemis (prevalensi 25%)
    laporan_kasus1("Daerah Endemis (prevalensi 25%)", 2000, 0.25, 0.90, 0.10)

    # Kasus 2: Naive Bayes
    print("=" * 62)
    print("KASUS 2 - Diagnosis Tifus vs Infeksi Virus (Naive Bayes)")
    print("=" * 62)
    pasien_a = {"Demam Sore-Malam": True, "Lidah Kotor": False,
                "Mual/Nyeri Perut": True}
    pasien_b = {"Demam Sore-Malam": True, "Lidah Kotor": True,
                "Mual/Nyeri Perut": False}
    laporan_kasus2("PASIEN A", pasien_a)
    laporan_kasus2("PASIEN B", pasien_b)