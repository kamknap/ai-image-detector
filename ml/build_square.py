"""
Druga wersja zbioru: kwadrat ze srodka zamiast splaszczania, te same obrazy i ten sam podzial.

Powod: test rozmiaru (ml/size_test.py, 22.12.2026) pokazal, ze modele uczone na obrazach splaszczonych do
200x200 px korzystaja z proporcji. Tu kazdy obraz przechodzi przez:
  1. wyciecie kwadratu o boku rownym krotszemu bokowi (srodek, przesuniecie wyrownane do siatki 16 px JPEG),
  2. zapis jako JPEG 75 w pelnej rozdzielczosci (wiekszosc obrazow wygenerowanych w OpenFake nie byla JPEG;
     75 to mediana jakosci plikow zrodlowych JPEG w probce z testu rozmiaru),
  3. zmniejszenie do 224x224 px i zapis JPEG 95.
Obrazy o krotszym boku < 224 px odpadaja, zeby zadnego nie trzeba bylo powiekszac.

Zeby wyniki dalo sie porownac ze starymi, skladem steruja STARE manifesty: obraz z dawnego train/val/test trafia
do tej samej czesci. Braki po odrzuconych malych zdjeciach uzupelniaja zdjecia, ktore byly pobrane, ale nieuzyte.
Potem nadmiar obrazow wygenerowanych jest losowo usuwany, zeby klasy byly rowne.
Obrazy uzyte w tescie rozmiaru nie wchodza do zbioru, bo pochodza spoza starych indeksow.

Stary zbior pozostaje bez zmian. Wynik trafia do osobnego katalogu:
  <data-root>/square224/  (aidata_images.tar, manifests/, parts/, pozniej models/)

Uzycie (Colab, CPU wystarczy, wznawialne):
    !python ml/build_square.py
"""
import argparse
import glob
import io
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import ARCHIVE_NAME, COCOAI_LABEL_B, normalize_generator, save_resized
from size_test import (COCOAI, OPENFAKE, OPENFAKE_REV, fetch, fingerprint, jpeg_quality, list_parquet,
                       resolve_revision)

SIZE = 224
JPEG_Q = 75
OPENFAKE_ROWS = 120000          # tyle wierszy przejrzala budowa z 14.11.2026
CHECK_EVERY = 10                # co ktory obraz porownac ze starym plikiem
SPLITS = ["train", "val", "test"]
SUBDIR = "square224"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/content/drive/MyDrive/ai-image-detector")
    p.add_argument("--old-root", default="/content/aidata", help="Rozpakowany stary zbior")
    p.add_argument("--work-dir", default="/content/aidata_square")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def require_drive(data_root):
    """Przerywa, gdy Dysk nie jest podlaczony: inaczej wyniki zapisalyby sie tylko na dysku Colaba."""
    if data_root.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit("Dysk Google nie jest podlaczony. Uruchom: from google.colab import drive; "
                         "drive.mount('/content/drive')")
    if not os.path.exists(os.path.join(data_root, ARCHIVE_NAME)):
        raise SystemExit(f"Brak {data_root}/{ARCHIVE_NAME}. Sprawdz, czy podlaczono wlasciwy Dysk.")


# --------------------------------------------------------------------------- #
# Obraz
# --------------------------------------------------------------------------- #
def to_square(img):
    """Kwadrat ze srodka -> JPEG 75 -> 224x224 px."""
    from PIL import Image
    s = min(img.size)
    x, y = ((d - s) // 2 // 16 * 16 for d in img.size)
    buf = io.BytesIO()
    img.crop((x, y, x + s, y + s)).save(buf, "JPEG", quality=JPEG_Q)
    return Image.open(buf).convert("RGB").resize((SIZE, SIZE))


def work(task):
    """Zwraca wiersz metadanych; status: ok | maly | blad; diff = roznica wzgledem starego pliku (kontrola)."""
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    data, row, out_root, old_file = task
    try:
        img = Image.open(io.BytesIO(data))
        row.update(w=img.size[0], h=img.size[1], fmt=img.format, jpeg_q=jpeg_quality(img), diff=np.nan)
        small = min(img.size) < SIZE
        if small and not old_file:
            return {**row, "status": "maly"}
        rgb = img.convert("RGB")
        if old_file:
            tmp = os.path.join(out_root, f"_chk_{os.getpid()}.jpg")
            save_resized(rgb, tmp, 200)
            a, b = fingerprint(tmp).astype(float), fingerprint(old_file).astype(float)
            row["diff"] = float(np.sqrt(((a - b) ** 2).mean()))
        if small:
            return {**row, "status": "maly"}
        to_square(rgb).save(os.path.join(out_root, row["path"]), "JPEG", quality=95)
        return {**row, "status": "ok"}
    except Exception as e:
        return {**row, "status": "blad", "blad": f"{type(e).__name__}: {e}"[:200]}


# --------------------------------------------------------------------------- #
# Stary zbior -> lista potrzebnych obrazow
# --------------------------------------------------------------------------- #
def load_plan(old_root):
    """Slownik path -> (label, generator, source, split). 'spare' = pobrane zdjecia spoza manifestow."""
    man = os.path.join(old_root, "manifests")
    parts = [pd.read_csv(os.path.join(man, f"{s}.csv")).assign(split=s) for s in SPLITS]
    ho = pd.read_csv(os.path.join(man, "test_heldout.csv"))
    parts.append(ho[ho.label == 1].assign(split="heldout"))
    used = pd.concat(parts, ignore_index=True)
    idx = pd.concat([pd.read_csv(os.path.join(old_root, d, "_index.csv"))
                     for d in ("cocoai_extracted", "openfake_extracted")], ignore_index=True)
    spare = idx[(idx.label == 0) & ~idx.path.isin(set(used.path))].assign(split="spare")
    plan = pd.concat([used, spare], ignore_index=True)[["path", "label", "generator", "source", "split"]]
    if plan.path.duplicated().any():
        raise SystemExit("Powtorzone sciezki w starych manifestach; przerwij i zglos w czacie")
    print("[plan] obrazy do przetworzenia:\n" + plan.groupby(["split", "label"]).size().to_string())
    return plan, set(ho[ho.label == 0].path)


# --------------------------------------------------------------------------- #
# Zrodla
# --------------------------------------------------------------------------- #
def offsets(repo, files, rev, stop=None):
    """Numer pierwszego wiersza kazdego pliku (czyta same stopki parquet)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs, out, off = HfFileSystem(), [], 0
    for f in files:
        if stop is not None and off >= stop:
            break
        out.append((f, off))
        with fs.open(f"datasets/{repo}@{rev}/{f}") as fh:
            off += pq.ParquetFile(fh).metadata.num_rows
    return out


def tasks(kind, path, off, todo, out_root, old_root):
    """Zadania dla jednego pliku parquet. todo: path -> (label, generator)."""
    import pyarrow.parquet as pq
    cols = ["Image", "Label_A", "Label_B"] if kind == "cocoai" else ["image", "label", "model"]
    i, n = off - 1, 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=16, columns=cols):
        for ex in b.to_pylist():
            i += 1
            if kind == "cocoai":
                rel, data = f"cocoai_extracted/cocoai_{i}.jpg", ex["Image"]["bytes"]
                label, model = int(ex["Label_A"]), ""
                gen = COCOAI_LABEL_B.get(int(ex["Label_B"]), "unknown")
            else:                                          # prepare_openfake() liczylo wiersze od 1
                rel, data = f"openfake_extracted/openfake_{i + 1}.jpg", (ex["image"] or {}).get("bytes")
                label, model = int(str(ex["label"]).lower() != "real"), str(ex["model"])
                gen = normalize_generator(model) if label else "real"
            if rel not in todo:
                continue
            if todo[rel] != (label, gen):
                raise SystemExit(f"[{kind}] {rel}: w starym zbiorze {todo[rel]}, teraz {(label, gen)}. Kolejnosc "
                                 "wierszy na Hugging Face sie zmienila; wklej ten komunikat w czacie.")
            n += 1
            old = os.path.join(old_root, rel) if n % CHECK_EVERY == 1 else ""
            yield data, dict(path=rel, model=model), out_root, old


def process(kind, path, off, todo, out_root, old_root, pool):
    rows, buf = [], []

    def flush():
        rows.extend(pool.map(work, buf, chunksize=2))
        buf.clear()

    for t in tasks(kind, path, off, todo, out_root, old_root):
        buf.append(t)
        if len(buf) == 32:
            flush()
    flush()
    return pd.DataFrame(rows)


def save_part(out_root, meta, dst):
    """Jedno archiwum na plik zrodlowy; .partial chroni przed uznaniem przerwanego zapisu za gotowy."""
    name = os.path.basename(dst)[:-4]
    meta_file = os.path.join(out_root, "_meta", f"{name}.csv")
    meta.to_csv(meta_file, index=False)
    with tarfile.open(dst + ".partial", "w") as t:
        t.add(meta_file, arcname=f"_meta/{name}.csv")
        for p in meta.path[meta.status == "ok"]:
            t.add(os.path.join(out_root, p), arcname=p)
    os.replace(dst + ".partial", dst)


def build_source(kind, repo, files, rev, plan, args, pool, parts):
    p = plan[plan.source == kind]
    todo = {r.path: (int(r.label), r.generator) for r in p.itertuples()}
    out_root, tmp = args.work_dir, os.path.join(args.work_dir, "_tmp")
    name = lambda k: f"{kind}_{k:03d}"
    pending = []
    for k, (f, off) in enumerate(files):
        dst = os.path.join(parts, name(k) + ".tar")
        if os.path.exists(dst):
            if not os.path.exists(os.path.join(out_root, "_meta", name(k) + ".csv")):
                with tarfile.open(dst) as t:
                    t.extractall(out_root, filter="data")
        else:
            pending.append((k, f, off, dst))
    print(f"[{kind}] plikow: {len(files)}, gotowych: {len(files) - len(pending)}")
    with ThreadPoolExecutor(1) as bg:                      # kolejny plik pobiera sie w tle
        fut = [None] * (len(pending) + 1)
        for j, (k, f, off, dst) in enumerate(pending):
            t0 = time.time()
            fut[j] = fut[j] or bg.submit(fetch, repo, f, rev, tmp)
            path = fut[j].result()
            if j + 1 < len(pending):
                fut[j + 1] = bg.submit(fetch, repo, pending[j + 1][1], rev, tmp)
            meta = process(kind, path, off, todo, out_root, args.old_root, pool)
            os.remove(path)
            if not len(meta):
                meta = pd.DataFrame(columns=["path", "model", "w", "h", "fmt", "jpeg_q", "diff", "status"])
            d = meta["diff"].dropna()
            if len(d) and (d > 3).mean() > 0.05:
                raise SystemExit(f"[{kind}] {f}: {(d > 3).sum()}/{len(d)} obrazow nie zgadza sie ze starym zbiorem; "
                                 "wklej ten komunikat w czacie.")
            save_part(out_root, meta, dst)
            st = meta.status.value_counts().to_dict()
            print(f"   {j + 1}/{len(pending)} {os.path.basename(f)}: {st} | zgodne ze starym zbiorem "
                  f"{int((d <= 3).sum())}/{len(d)} | {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- #
# Manifesty
# --------------------------------------------------------------------------- #
def take(df, n, seed):
    """n wierszy z zachowaniem proporcji generatorow i zrodel."""
    if n >= len(df):
        return df
    g = df.sample(frac=1, random_state=seed)
    rank = g.groupby(["generator", "source"]).cumcount() + 0.5
    size = g.groupby(["generator", "source"])["path"].transform("size")
    return g.assign(_r=rank / size).sort_values("_r", kind="stable").head(n).drop(columns="_r")


def build_manifests(plan, meta, old_ho_real, seed):
    df = plan.merge(meta[meta.status == "ok"].drop(columns=["status", "diff"]), on="path", how="inner")
    spare = df[df.split == "spare"].sample(frac=1, random_state=seed)
    real = {s: df[(df.split == s) & (df.label == 0)] for s in SPLITS}
    fake = {s: df[(df.split == s) & (df.label == 1)] for s in SPLITS}
    gap = {s: max(0, len(fake[s]) - len(real[s])) for s in SPLITS}
    total, start, out = sum(gap.values()), 0, {}
    for s in SPLITS:                                       # wolne zdjecia dzielone proporcjonalnie do brakow
        n = min(gap[s], int(len(spare) * gap[s] / total)) if total else 0
        r = pd.concat([real[s], spare.iloc[start:start + n]])
        start += n
        n = min(len(r), len(fake[s]))
        out[s] = pd.concat([take(r, n, seed), take(fake[s], n, seed)])
    ho = df[df.split == "heldout"]
    r = out["test"][out["test"].label == 0]
    r = pd.concat([r[r.path.isin(old_ho_real)], r[~r.path.isin(old_ho_real)].sample(frac=1, random_state=seed)])
    n = min(len(ho), len(r))
    out["test_heldout"] = pd.concat([ho.head(n), r.head(n)])
    cols = ["path", "label", "generator", "source", "w", "h", "fmt", "jpeg_q", "model"]
    return {k: v.sample(frac=1, random_state=seed)[cols].reset_index(drop=True) for k, v in out.items()}


def main():
    args = parse_args()
    from train import prepare_image_root
    require_drive(args.data_root)
    dst_root = os.path.join(args.data_root, SUBDIR)
    archive = os.path.join(dst_root, ARCHIVE_NAME)
    if os.path.exists(archive):
        raise SystemExit(f"Nowy zbior juz istnieje: {archive}. Mozna trenowac (ml/run_square.py).")
    parts = os.path.join(dst_root, "parts")
    for d in (parts, *(os.path.join(args.work_dir, x) for x in ("_meta", "cocoai_extracted", "openfake_extracted"))):
        os.makedirs(d, exist_ok=True)
    prepare_image_root(args.data_root, args.old_root)
    plan, old_ho_real = load_plan(args.old_root)

    revs_file = os.path.join(dst_root, "revisions.json")   # te same rewizje po wznowieniu
    revs = json.load(open(revs_file)) if os.path.exists(revs_file) else {}
    of_rev = resolve_revision(OPENFAKE, revs.get("openfake", OPENFAKE_REV))
    co_rev = resolve_revision(COCOAI, revs.get("cocoai"))
    json.dump({"openfake": of_rev, "cocoai": co_rev}, open(revs_file, "w"), indent=2)

    co_files = [f for s in ("validation", "train", "test") for f in list_parquet(COCOAI, co_rev, f"data/{s}-")]
    with Pool(max(2, os.cpu_count() or 2)) as pool:
        build_source("cocoai", COCOAI, offsets(COCOAI, co_files, co_rev), co_rev, plan, args, pool, parts)
        build_source("openfake", OPENFAKE,
                     offsets(OPENFAKE, list_parquet(OPENFAKE, of_rev, "core/train-"), of_rev, OPENFAKE_ROWS),
                     of_rev, plan, args, pool, parts)

    meta = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(args.work_dir, "_meta", "*.csv")))],
                     ignore_index=True)
    missing = len(plan) - len(meta)
    status = plan.merge(meta[["path", "status"]], on="path", how="left").fillna({"status": "brak"})
    print("\n[kontrola] status obrazow:\n" + status.groupby(["source", "label", "status"]).size().to_string())
    if missing > 0.01 * len(plan) or (status.status == "blad").mean() > 0.01:
        raise SystemExit(f"Za duzo brakow ({missing}) lub bledow; wklej ten komunikat w czacie.")

    man = os.path.join(args.work_dir, "manifests")
    os.makedirs(man, exist_ok=True)
    out = build_manifests(plan, meta, old_ho_real, args.seed)
    for k, v in out.items():
        v.to_csv(os.path.join(man, f"{k}.csv"), index=False)
        print(f"[manifest] {k:13s}: {len(v):>6} | klasy={v.label.value_counts().to_dict()} | "
              f"generatory={v.generator.nunique()}")
    counts = pd.concat([v.assign(split=k) for k, v in out.items()])
    counts.groupby(["split", "source", "generator", "label"]).size().rename("n").reset_index().to_csv(
        os.path.join(man, "per_generator_counts.csv"), index=False)
    json.dump({"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "openfake_revision": of_rev, "cocoai_revision": co_rev,
               "preprocessing": f"kwadrat ze srodka -> JPEG {JPEG_Q} -> {SIZE}x{SIZE} (bicubic) -> JPEG 95; "
                                f"krotszy bok >= {SIZE} px",
               "seed": args.seed, "status": status.groupby(["source", "status"]).size().rename("n").reset_index()
               .to_dict("records"), "splits": {k: len(v) for k, v in out.items()}},
              open(os.path.join(man, "dataset_info.json"), "w"), indent=2, ensure_ascii=False)
    shutil.copytree(man, os.path.join(dst_root, "manifests"), dirs_exist_ok=True)

    print("[tar] zapisuje archiwum na Dysku...")
    keep = pd.concat(out.values()).path.unique()
    with tarfile.open(archive + ".partial", "w") as t:
        t.add(man, arcname="manifests")
        for p in keep:
            t.add(os.path.join(args.work_dir, p), arcname=p)
    os.replace(archive + ".partial", archive)
    print(f"\nGOTOWE: {archive} ({os.path.getsize(archive) / 1e9:.2f} GB, {len(keep)} obrazow)")


if __name__ == "__main__":
    main()
