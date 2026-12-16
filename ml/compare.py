"""
Porownanie dwoch modeli na TYCH SAMYCH obrazach testowych (test i test_heldout).

Czyta predictions_<zbior>.csv z dwoch katalogow ewaluacji (np. models/eval i models/eval_vits)
i liczy:
  1. Roznice metryk B - A z 95% CI z PAROWANEGO bootstrapu (losujemy te same obrazy dla obu
     modeli, wiec CI uwzglednia, ze modele myla sie na podobnych przykladach).
  2. Test McNemara (dokladny, dwumianowy) dla trafnosci przy progu 0.5: patrzy tylko na obrazy,
     na ktorych modele sie ROZNIA (A dobrze / B zle vs A zle / B dobrze). Osobno: wszystkie obrazy,
     tylko AI (recall), tylko realne (specyficznosc).
  3. Test DeLonga dla roznicy AUC dwoch skorelowanych krzywych ROC (te same obrazy).
  4. Luke generalizacji: spadek metryki test -> test_heldout dla kazdego modelu oraz roznice tych
     spadkow (B - A) z 95% CI z bootstrapu. Odpowiada na pytanie, ktory model MNIEJ traci na
     nieznanym generatorze.

Uzycie (Colab, wystarczy CPU; wymaga wczesniejszego eval.py dla obu modeli):
    !python ml/compare.py --a eval --b eval_vits --name-a EfficientNet-B0 --name-b ViT-S/16
Wynik: models/compare_<a>_vs_<b>/ (comparison.csv, generalization_gap.csv, summary.md)
"""
import os
import json
import argparse

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Metryki
# --------------------------------------------------------------------------- #
def ece_score(y, prob, n_bins=15):
    conf = np.maximum(prob, 1 - prob)
    correct = ((prob >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def auc_score(y, prob):
    """AUC = P(losowy fake ma wyzszy wynik niz losowy real) — przez rangi (Mann-Whitney)."""
    from scipy.stats import rankdata
    r = rankdata(prob)
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    return {
        "accuracy": (pred == y).mean(),
        "recall": (pred[y == 1] == 1).mean(),
        "specificity": (pred[y == 0] == 0).mean(),
        "auc": auc_score(y, prob),
        "ece": ece_score(y, prob),
        "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
    }


METRICS = ["accuracy", "recall", "specificity", "auc", "ece", "log_loss"]


# --------------------------------------------------------------------------- #
# Testy statystyczne
# --------------------------------------------------------------------------- #
def mcnemar_exact(correct_a, correct_b):
    """Dokladny test McNemara. b = A dobrze & B zle, c = A zle & B dobrze.
    H0: oba modele myla sie rownie czesto (b i c pochodza z Bin(b+c, 0.5))."""
    from scipy.stats import binomtest
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, prob_a, prob_b):
    """Test DeLonga (implementacja Sun & Xu, 2014) dla roznicy AUC dwoch modeli ocenianych
    na tych samych obrazach. Zwraca (auc_a, auc_b, z, p)."""
    from scipy.stats import norm
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (prob_a, prob_b):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    cov = np.cov(np.array(v01)) / m + np.cov(np.array(v10)) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[1] - aucs[0]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * norm.sf(abs(z))


# --------------------------------------------------------------------------- #
# Dane
# --------------------------------------------------------------------------- #
def load_pair(models_dir, a, b, split):
    """Laczy predykcje obu modeli po sciezce obrazu (te same obrazy, ta sama kolejnosc)."""
    da = pd.read_csv(os.path.join(models_dir, a, f"predictions_{split}.csv"))
    db = pd.read_csv(os.path.join(models_dir, b, f"predictions_{split}.csv"))
    m = da[["path", "label", "prob"]].merge(db[["path", "label", "prob"]], on="path", suffixes=("_a", "_b"))
    if len(m) != len(da) or len(m) != len(db):
        raise ValueError(f"[{split}] zbiory predykcji sie roznia ({len(da)} vs {len(db)}, wspolnych {len(m)}) "
                         "— modele musza byc ocenione na tych samych manifestach")
    if not (m.label_a == m.label_b).all():
        raise ValueError(f"[{split}] niezgodne etykiety dla tych samych obrazow")
    return m.label_a.to_numpy(), m.prob_a.to_numpy(), m.prob_b.to_numpy()


def boot_indices(y, n_boot, rng):
    """Bootstrap stratyfikowany po klasie: kazda proba ma te same liczby real/AI co oryginal
    (recall i specyficznosc sa wtedy zawsze dobrze okreslone)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def md_table(df):
    """Tabela Markdown bez zaleznosci od pakietu tabulate."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    p = argparse.ArgumentParser(description="Porownanie dwoch modeli (McNemar, DeLong, bootstrap)")
    p.add_argument("--data-root", default="/content/drive/MyDrive/ai-image-detector")
    p.add_argument("--a", default="eval", help="Katalog ewaluacji modelu A (w models/)")
    p.add_argument("--b", default="eval_vits", help="Katalog ewaluacji modelu B (w models/)")
    p.add_argument("--name-a", default="EfficientNet-B0")
    p.add_argument("--name-b", default="ViT-S/16")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    models_dir = os.path.join(args.data_root, "models")
    out_dir = os.path.join(models_dir, f"compare_{args.a}_vs_{args.b}")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    A, B = args.name_a, args.name_b
    print(f"[info] A = {A} ({args.a}) | B = {B} ({args.b}) | bootstrap {args.n_boot} prob | wyniki -> {out_dir}")

    rows, boots, data = [], {}, {}
    for split in ["test", "test_heldout"]:
        y, pa, pb = load_pair(models_dir, args.a, args.b, split)
        data[split] = (y, pa, pb)
        ma, mb = metrics(y, pa), metrics(y, pb)
        # parowany bootstrap: te same indeksy dla obu modeli
        bs = {k: [] for k in METRICS}
        bs_a = {k: [] for k in METRICS}
        bs_b = {k: [] for k in METRICS}
        for i in boot_indices(y, args.n_boot, rng):
            xa, xb = metrics(y[i], pa[i]), metrics(y[i], pb[i])
            for k in METRICS:
                bs[k].append(xb[k] - xa[k]); bs_a[k].append(xa[k]); bs_b[k].append(xb[k])
        boots[split] = (bs_a, bs_b)

        ca, cb = (pa >= 0.5).astype(int) == y, (pb >= 0.5).astype(int) == y
        mc = {"accuracy": mcnemar_exact(ca, cb),
              "recall": mcnemar_exact(ca[y == 1], cb[y == 1]),
              "specificity": mcnemar_exact(ca[y == 0], cb[y == 0])}
        _, _, z, p_delong = delong_test(y, pa, pb)

        print(f"\n=== {split} (n={len(y)}) ===")
        print(f"  {'metryka':12s} {A:>16s} {B:>16s} {'B - A':>9s}  95% CI roznicy      test")
        for k in METRICS:
            lo, hi = ci(bs[k])
            if k in mc:
                b_, c_, pv = mc[k]
                test = f"McNemar p={pv:.4g} (A lepszy: {b_}, B lepszy: {c_})"
            elif k == "auc":
                test, pv, b_, c_ = f"DeLong z={z:.2f}, p={p_delong:.4g}", p_delong, None, None
            else:
                test, pv, b_, c_ = "", None, None, None
            print(f"  {k:12s} {ma[k]:16.4f} {mb[k]:16.4f} {mb[k] - ma[k]:+9.4f}  [{lo:+.4f}, {hi:+.4f}]  {test}")
            rows.append({"zbior": split, "metryka": k, A: round(ma[k], 4), B: round(mb[k], 4),
                         "roznica_B_minus_A": round(mb[k] - ma[k], 4),
                         "ci95_roznicy": f"[{lo:+.4f}, {hi:+.4f}]",
                         "test": "McNemar (dokladny)" if k in mc else ("DeLong" if k == "auc" else "bootstrap"),
                         "p": None if pv is None else float(f"{pv:.4g}"),
                         "n_A_lepszy": b_, "n_B_lepszy": c_})

    # --- luka generalizacji: spadek test -> held-out, porownanie modeli ---
    gap_rows = []
    print(f"\n=== Luka generalizacji (test -> test_heldout; spadek > 0 = gorzej na nieznanym generatorze) ===")
    for k in ["accuracy", "recall", "auc"]:
        yt, pat, pbt = data["test"]; yh, pah, pbh = data["test_heldout"]
        ga = metrics(yt, pat)[k] - metrics(yh, pah)[k]
        gb = metrics(yt, pbt)[k] - metrics(yh, pbh)[k]
        # test i held-out to rozne obrazy -> losujemy je niezaleznie, ale parami dla modeli
        (ta, tb), (ha, hb) = boots["test"], boots["test_heldout"]
        d = np.array(tb[k]) - np.array(hb[k]) - (np.array(ta[k]) - np.array(ha[k]))
        lo, hi = ci(d)
        print(f"  {k:9s} spadek {A}: {ga:+.4f} | spadek {B}: {gb:+.4f} | roznica spadkow (B - A): "
              f"{gb - ga:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
        gap_rows.append({"metryka": k, f"spadek_{A}": round(ga, 4), f"spadek_{B}": round(gb, 4),
                         "roznica_spadkow_B_minus_A": round(gb - ga, 4), "ci95": f"[{lo:+.4f}, {hi:+.4f}]"})
    print("  (CI roznicy spadkow obejmujace 0 = brak dowodu, ze ktorykolwiek model generalizuje lepiej)")

    comp, gap = pd.DataFrame(rows), pd.DataFrame(gap_rows)
    for c in ["n_A_lepszy", "n_B_lepszy"]:
        comp[c] = comp[c].astype("Int64")
    comp.to_csv(os.path.join(out_dir, "comparison.csv"), index=False)
    gap.to_csv(os.path.join(out_dir, "generalization_gap.csv"), index=False)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(f"# {A} vs {B}\n\nParowany bootstrap: {args.n_boot} prob, seed {args.seed}.\n\n")
        f.write(md_table(comp) + "\n\n## Luka generalizacji\n\n" + md_table(gap) + "\n")
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=2)
    print(f"\nGotowe. Pliki w: {out_dir}")


if __name__ == "__main__":
    main()
