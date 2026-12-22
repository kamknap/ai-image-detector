"""
Test wplywu PIERWOTNEGO rozmiaru i ksztaltu obrazu na wyniki gotowych modeli (bez treningu).

Problem: wszystkie obrazy zapisano jako 200x200 px bez zachowania proporcji, a pierwotne rozmiary roznia
sie miedzy klasami. Sprawdzamy, czy modele z tego korzystaja. Obrazy pochodza spoza treningu:
  - OpenFake: dalsze pliki niz w budowie zbioru (przejrzala pierwsze 120 000 wierszy). Rewizja z 14.11.2026
    zniknela z Hugging Face, wiec kazdy obraz jest dodatkowo porownywany z openfake_extracted i odrzucany,
    jesli juz tam jest,
  - COCOAI: tylko obrazy, ktorych nie ma w cocoai_extracted/_index.csv.

Dwa rodzaje testow:
  1. PARY (ten sam obraz w kilku wersjach, kazda przechodzi potem przez save_resized() z prepare_data.py):
       zdjecia:       orig | sq = kwadrat ze srodka | ctrl = wycinek o TEJ SAMEJ powierzchni, stare proporcje
       wygenerowane:  orig | r43 = wycinek 4:3      | ctrl = kwadrat o tej samej powierzchni
       duze zdjecia:  sq | ds1024 = ten sam kwadrat najpierw zmniejszony do 1024 px | sq1024 = kwadrat 1024 px
     sq - ctrl  mierzy sam ksztalt; ds1024 - sq mierzy sam slad skalowania (tresc identyczna).
  2. DOPASOWANE ROZMIARY (OpenFake): zdjecia i obrazy wygenerowane wazone tak, by mialy ten sam rozklad
     krotszego boku (przedzialy co 10%) i proporcji. Zdjecia tylko z LAION, bo Pexels to prawie wylacznie
     bardzo duze pliki i mieszalby wplyw rozmiaru z wplywem zrodla.

REGULA (ustalona PRZED uruchomieniem), dla roznicy w punktach procentowych i jej 95% CI:
  SPADEK            roznica < -2 pp i caly CI ponizej 0
  BRAK SPADKU       caly CI powyzej -2 pp
  NIEROZSTRZYGNIETE pozostale przypadki oraz n < 2000 -> zwiekszyc probe

Uzycie (Colab):
    !python ml/size_test.py --build     # CPU wystarczy; pobiera obrazy, wznawialne
    !python ml/size_test.py --eval      # GPU; ocena modeli i raport
Wynik: <data-root>/size_test/ (raport.md, wyniki.csv, predictions<tag>.csv, meta.csv)
"""
import argparse
import glob
import io
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import COCOAI_LABEL_B, normalize_generator, save_resized

OPENFAKE = "ComplexDataLab/OpenFake"
OPENFAKE_REV = "d55c35d7425ae688a161c5026000352e0e91d331"   # stan z 22.12.2026 (rewizja z budowy, 00b2f0ae, usunieta)
COCOAI = "Rajarshi-Roy-research/Defactify_Image_Dataset"
SAVE_SIZE = 200
FP_TOL = 2.0                    # prog zgodnosci odciskow obrazow (RMS w skali 0-255)
MARGIN = 2.0                    # prog reguly decyzji [pp]
MIN_N = 2000                    # mniejsza proba nie rozstrzyga
SQUARE_TOL = 0.02               # |ln(szer/wys)| ponizej tego = obraz kwadratowy
TAGS = ["_224", "_vits", "_vits_s43", "", "_s43"]
NAMES = {"_224": "EffNet @224 s42", "_vits": "ViT-S @224 s42", "_vits_s43": "ViT-S @224 s43",
         "": "EffNet @200 s42", "_s43": "EffNet @200 s43"}
MAIN_PAIR = ("_224", "_vits")   # porownanie architektur: to samo wejscie i ziarno


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/content/drive/MyDrive/ai-image-detector")
    p.add_argument("--local-root", default="/content/aidata")
    p.add_argument("--work-dir", default="/content/size_test")
    p.add_argument("--build", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--tags", nargs="*", default=TAGS)
    p.add_argument("--pairs", type=int, default=2200, help="Pary na zrodlo zdjec (LAION, Pexels, COCO) i na klase wygenerowana (>= 2000 wg ustalen)")
    p.add_argument("--target-ess", type=int, default=2000,
                   help="Efektywna liczebnosc dopasowanej proby, po ktorej konczymy pobieranie OpenFake")
    p.add_argument("--max-fake", type=int, default=12000)
    p.add_argument("--first-shard", type=int, default=300, help="Trening uzyl plikow ok. 0-31 z 608")
    p.add_argument("--max-shards", type=int, default=17)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Wersje obrazu
# --------------------------------------------------------------------------- #
def center_crop(img, w, h):
    W, H = img.size
    w, h = min(W, max(1, round(w))), min(H, max(1, round(h)))
    x, y = (W - w) // 2, (H - h) // 2
    return img.crop((x, y, x + w, y + h))


def make_variants(img, label, pair, scale):
    out = {"orig": img}
    w, h = img.size
    s = min(w, h)
    if pair and label == 0:
        k = (s * s / (w * h)) ** 0.5                       # ta sama powierzchnia co kwadrat s x s
        out["sq"] = center_crop(img, s, s)
        out["ctrl"] = center_crop(img, w * k, h * k)
    elif pair:
        out["r43"] = center_crop(img, s, 0.75 * s)
        out["ctrl"] = center_crop(img, s * 0.75 ** 0.5, s * 0.75 ** 0.5)
    if scale:
        out["ds1024"] = out["sq"].resize((1024, 1024))
        out["sq1024"] = center_crop(img, 1024, 1024)
    return out


def jpeg_quality(img):
    """Przyblizona jakosc JPEG (skala IJG) z tablicy kwantyzacji luminancji; NaN dla innych formatow."""
    q = getattr(img, "quantization", None)
    if not q:
        return np.nan
    scale = 100 * sum(q[min(q)]) / 3685                     # 3685 = suma standardowej tablicy luminancji
    return float(np.clip(100 - scale / 2 if scale <= 100 else 5000 / scale, 1, 100))


def work(task):
    """Dekoduje jeden obraz, zapisuje jego wersje jako 200x200 i zwraca wiersze metadanych."""
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    data, base, out_dir, pair, scale = task
    try:
        img = Image.open(io.BytesIO(data))
        base.update(fmt=img.format, jpeg_q=jpeg_quality(img))
        rows = []
        for name, v in make_variants(img.convert("RGB"), base["label"], pair, scale).items():
            rel = f"{base['uid']}_{name}.jpg"
            save_resized(v, os.path.join(out_dir, rel), SAVE_SIZE)
            rows.append({**base, "variant": name, "path": rel})
        return rows
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Dopasowanie rozmiarow
# --------------------------------------------------------------------------- #
def strata(df):
    """Warstwa = przedzial krotszego boku (co 10%) x przedzial proporcji (co ok. 15%, kwadraty osobno).
    Taki podzial rozroznia 4:3, 3:2 i 16:9 oraz orientacje pozioma i pionowa."""
    s = np.floor(np.log(df[["w", "h"]].min(axis=1)) / np.log(1.1)).astype(int)
    r = np.log(df.w / df.h)
    a = np.where(r.abs() < SQUARE_TOL, 49, np.clip(np.round(r / 0.15), -20, 20) + 20).astype(int)
    return (s * 50 + a).to_numpy()


def match_weights(st, y):
    """Wagi wyrownujace rozklad warstw: w kazdej warstwie obie klasy dostaja mase min(n_real, n_fake)."""
    n = int(st.max()) + 1
    c0, c1 = np.bincount(st[y == 0], minlength=n), np.bincount(st[y == 1], minlength=n)
    m = np.minimum(c0, c1).astype(float)
    return np.where(y == 0, m[st] / np.maximum(c0[st], 1), m[st] / np.maximum(c1[st], 1))


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum()) if w.sum() else 0.0


def matching_pool(meta):
    """Zdjecia z LAION + obrazy wygenerowane bez Imagena (OpenFake, wersja orig)."""
    m = meta[(meta.source == "openfake") & (meta.variant == "orig")]
    return m[((m.label == 0) & (m.model == "laion")) | ((m.label == 1) & (m.generator != "imagen"))]


def matched_ess(meta):
    """Efektywna liczebnosc dopasowanej proby (mniejsza z klas)."""
    p = matching_pool(meta) if len(meta) else meta
    if not len(p) or p.label.nunique() < 2:
        return 0.0
    y = p.label.to_numpy()
    w = match_weights(strata(p), y)
    return min(ess(w[y == 0]), ess(w[y == 1]))


# --------------------------------------------------------------------------- #
# Budowa probki
# --------------------------------------------------------------------------- #
def save_part(out_dir, rows, dst):
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "_meta.csv"), index=False)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with tarfile.open(dst + ".partial", "w") as t:
        t.add(out_dir, arcname=os.path.basename(out_dir))
    os.replace(dst + ".partial", dst)


def load_meta(args):
    """Rozpakowuje gotowe czesci z Drive i laczy ich metadane (sciezki wzgledem work-dir)."""
    metas = []
    for part in sorted(glob.glob(os.path.join(args.data_root, "size_test", "parts", "*.tar"))):
        name = os.path.basename(part)[:-4]
        d = os.path.join(args.work_dir, name)
        if not os.path.exists(os.path.join(d, ".ok")):
            with tarfile.open(part) as t:
                t.extractall(args.work_dir, filter="data")
            open(os.path.join(d, ".ok"), "w").close()
        m = pd.read_csv(os.path.join(d, "_meta.csv"), keep_default_na=False, na_values=[""])
        metas.append(m.assign(path=name + "/" + m.path, part=name))
    return pd.concat(metas, ignore_index=True) if metas else pd.DataFrame()


def image_size(data):
    from PIL import Image
    try:
        return Image.open(io.BytesIO(data)).size
    except Exception:
        return None


def is_square(w, h):
    return abs(np.log(w / h)) < SQUARE_TOL


def count_pairs(meta, source):
    """Ile par juz jest: zrodlo zdjec albo 'fake' -> liczba; 'fake_orig' = wszystkie obrazy wygenerowane."""
    if not len(meta):
        return {}
    m = meta[(meta.source == source) & (meta.variant == "ctrl")]
    c = m[m.label == 0].groupby("model").size().to_dict()
    c["fake"] = int((m.label == 1).sum())
    c["fake_orig"] = int(((meta.source == source) & (meta.label == 1) & (meta.variant == "orig")).sum())
    return c


def fetch(repo, filename, revision, tmp):
    from huggingface_hub import hf_hub_download
    for attempt in range(4):
        try:
            return hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_dir=tmp)
        except Exception as e:
            err = e
            print(f"   [pobieranie] {filename}: {type(e).__name__}, ponawiam...")
            time.sleep(10 * (attempt + 1))
    raise err


def list_parquet(repo, revision, prefix):
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                  if f.startswith(prefix) and f.endswith(".parquet"))


def resolve_revision(repo, revision):
    """Przypieta rewizja, a jesli autorzy ja usuneli: biezaca."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RevisionNotFoundError
    try:
        return HfApi().dataset_info(repo, revision=revision).sha
    except RevisionNotFoundError:
        sha = HfApi().dataset_info(repo).sha
        print(f"[UWAGA] rewizja {revision[:8]} nie istnieje, uzywam biezacej {sha[:8]}")
        return sha


def fingerprint(path):
    """Odcisk obrazu: miniatura 8x8 RGB. Odporny na drobne roznice zapisu JPEG."""
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((8, 8), Image.BOX), dtype=np.uint8).ravel()


def known_fingerprints(args, pool, root):
    """Odciski wszystkich obrazow OpenFake z wlasnego zbioru (liczone raz, potem z Drive)."""
    cache = os.path.join(args.data_root, "size_test", "known_fp.npy")
    files = sorted(glob.glob(os.path.join(root, "openfake_extracted", "*.jpg")))
    if not files:
        raise SystemExit(f"Brak obrazow OpenFake w {root}/openfake_extracted")
    if os.path.exists(cache):
        fp = np.load(cache)
        if len(fp) == len(files):
            return fp
    t0 = time.time()
    fp = np.stack(pool.map(fingerprint, files, chunksize=256))
    np.save(cache, fp)
    print(f"[openfake] odciski {len(fp)} obrazow ze zbioru: {time.time() - t0:.0f}s")
    return fp


def is_known(new, known, chunk=512):
    """Dla kazdego odcisku: czy w zbiorze jest obraz o RMS roznicy <= FP_TOL."""
    b = known.astype(np.float32)
    bb = (b ** 2).sum(1)
    out = []
    for i in range(0, len(new), chunk):
        a = new[i:i + chunk].astype(np.float32)
        d2 = (a ** 2).sum(1)[:, None] + bb[None] - 2 * a @ b.T
        out.append(d2.min(1) <= FP_TOL ** 2 * b.shape[1] + 1)   # +1: zapas na zaokraglenia float32
    return np.concatenate(out)


def check_first_rows(args, file, rev, known, n=64):
    """Kontrola filtra: poczatek strumienia byl w zbiorze, wiec te obrazy MUSZA zostac rozpoznane."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image
    tmp, fps = os.path.join(args.work_dir, "_chk.jpg"), []
    with HfFileSystem().open(f"datasets/{OPENFAKE}@{rev}/{file}") as fh:
        for b in pq.ParquetFile(fh).iter_batches(batch_size=16, columns=["image"]):
            for ex in b.to_pylist():
                save_resized(Image.open(io.BytesIO(ex["image"]["bytes"])), tmp, SAVE_SIZE)
                fps.append(fingerprint(tmp))
            if len(fps) >= n:
                break
    hit = int(is_known(np.stack(fps), known).sum())
    print(f"[openfake] kontrola filtra: rozpoznano {hit}/{len(fps)} obrazow z poczatku strumienia")
    if hit < len(fps) / 2:
        raise SystemExit("[openfake] poczatek strumienia nie pasuje do zbioru, wiec nie da sie potwierdzic, "
                         "ze nowe obrazy sa spoza treningu. Wklej ten komunikat w czacie.")


def drop_known(rows, out_dir, known):
    """Usuwa wszystkie wersje obrazow, ktore byly juz w zbiorze."""
    orig = [r for r in rows if r["variant"] == "orig"]
    if not orig:
        return rows
    hit = is_known(np.stack([fingerprint(os.path.join(out_dir, r["path"])) for r in orig]), known)
    bad = {r["uid"] for r, h in zip(orig, hit) if h}
    for r in rows:
        if r["uid"] in bad:
            os.remove(os.path.join(out_dir, r["path"]))
    print(f"   odrzucono {len(bad)}/{len(orig)} obrazow obecnych juz w zbiorze")
    return [r for r in rows if r["uid"] not in bad]


def openfake_tasks(path, shard, out_dir, c, args, known_gens):
    import pyarrow.parquet as pq
    row = -1
    for b in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image", "label", "model"]):
        for ex in b.to_pylist():
            row += 1
            data = (ex["image"] or {}).get("bytes")
            size = image_size(data) if data else None
            if size is None:
                continue
            w, h = size
            real = str(ex["label"]).lower() == "real"
            model = str(ex["model"]).lower()
            gen = "real" if real else normalize_generator(model)
            if gen not in known_gens:                      # generator nieobecny w treningu (nowszy niz zbior)
                continue
            if real:
                pair = not is_square(w, h) and c.get(model, 0) < args.pairs
                scale = pair and min(w, h) >= 1200
                if not pair and model != "laion":           # duze zdjecia Pexels tylko do limitu par
                    continue
                if pair:
                    c[model] = c.get(model, 0) + 1
            else:
                pair = is_square(w, h) and gen != "imagen" and c.get("fake", 0) < args.pairs
                scale = False
                if gen != "imagen":
                    if c.get("fake_orig", 0) >= args.max_fake and not pair:
                        continue
                    c["fake_orig"] = c.get("fake_orig", 0) + 1
                if pair:
                    c["fake"] = c.get("fake", 0) + 1
            base = dict(uid=f"of{shard:03d}_{row}", source="openfake", label=int(not real),
                        generator=gen, model=model, w=w, h=h)
            yield data, base, out_dir, pair, scale


def run_tasks(pool, tasks):
    rows, buf = [], []
    for t in tasks:
        buf.append(t)
        if len(buf) == 32:
            rows += [r for rs in pool.map(work, buf, chunksize=2) for r in rs]
            buf = []
    return rows + [r for rs in pool.map(work, buf, chunksize=2) for r in rs]


def build_openfake(args, pool, parts):
    from train import prepare_image_root
    rev = resolve_revision(OPENFAKE, OPENFAKE_REV)
    files = list_parquet(OPENFAKE, rev, "core/train-")
    print(f"[openfake] rewizja {rev[:8]}, plikow: {len(files)}; biore od nr {args.first_shard}")
    if args.first_shard * 1000 < 120000 and args.first_shard > 0:
        raise SystemExit("--first-shard zbyt niski: moglby siegnac wierszy uzytych w treningu")
    todo = list(range(args.first_shard, min(args.first_shard + args.max_shards, len(files))))
    tmp = os.path.join(args.work_dir, "_tmp")
    root = prepare_image_root(args.data_root, args.local_root)
    known_gens = set(pd.read_csv(os.path.join(root, "manifests", "train.csv")).generator) | {"real", "imagen"}
    known = known_fingerprints(args, pool, root)
    check_first_rows(args, files[0], rev, known)
    with ThreadPoolExecutor(1) as bg:                       # kolejny plik pobiera sie w tle
        nxt = {}

        def ask(i):
            dst = os.path.join(parts, f"of_{i:03d}.tar")
            if i in todo and i not in nxt and not os.path.exists(dst):
                nxt[i] = bg.submit(fetch, OPENFAKE, files[i], rev, tmp)

        for i in todo:
            meta = load_meta(args)
            e, c = matched_ess(meta), count_pairs(meta, "openfake")
            print(f"[openfake] dopasowana proba (ESS) {e:.0f}/{args.target_ess} | pary: {c}")
            if e >= args.target_ess and c.get("fake", 0) >= args.pairs:
                break
            dst = os.path.join(parts, f"of_{i:03d}.tar")
            if os.path.exists(dst):
                continue
            t0 = time.time()
            ask(i)
            path = nxt.pop(i).result()
            if e < args.target_ess * 0.8:
                ask(i + 1)
            t1 = time.time()
            out_dir = os.path.join(args.work_dir, f"of_{i:03d}")
            os.makedirs(out_dir, exist_ok=True)
            rows = run_tasks(pool, openfake_tasks(path, i, out_dir, c, args, known_gens))
            rows = drop_known(rows, out_dir, known)
            save_part(out_dir, rows, dst)
            open(os.path.join(out_dir, ".ok"), "w").close()
            os.remove(path)
            print(f"   plik {i}: {len(rows)} wersji | czekanie na plik {t1 - t0:.0f}s, obrazy {time.time() - t1:.0f}s")
        for f in nxt.values():
            if not f.cancel():
                f.result()
    meta = load_meta(args)
    e, c = matched_ess(meta), count_pairs(meta, "openfake")
    if e < args.target_ess or c.get("fake", 0) < args.pairs:
        print(f"[UWAGA] nie osiagnieto liczebnosci docelowych (ESS {e:.0f}, pary {c}); zwieksz --max-shards")


def build_cocoai(args, pool, parts):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image
    from train import prepare_image_root
    if os.path.exists(os.path.join(parts, "co_done.tar")):
        print("[cocoai] gotowe wczesniej")
        return
    root = prepare_image_root(args.data_root, args.local_root)
    seen = set(pd.read_csv(os.path.join(root, "cocoai_extracted", "_index.csv")).path.map(os.path.basename))
    # numeracja jak w prepare_cocoai(): splity w kolejnosci validation, train, test
    files = [f for s in ("validation", "train", "test") for f in list_parquet(COCOAI, None, f"data/{s}-")]
    fs, offs, off = HfFileSystem(), {}, 0
    for f in files:
        offs[f] = off
        with fs.open(f"datasets/{COCOAI}/{f}") as fh:
            off += pq.ParquetFile(fh).metadata.num_rows
    out_dir = os.path.join(args.work_dir, "co_done")
    os.makedirs(out_dir, exist_ok=True)
    c, rows, diffs = {0: 0, 1: 0}, [], []

    def tasks(path, off):
        i = off - 1
        for b in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["Image", "Label_A", "Label_B"]):
            for ex in b.to_pylist():
                i += 1
                data, label = ex["Image"]["bytes"], int(ex["Label_A"])
                name = f"cocoai_{i}.jpg"
                if name in seen:                            # kontrola numeracji na obrazach znanych
                    if len(diffs) < 20:
                        chk = os.path.join(args.work_dir, "_chk.jpg")
                        save_resized(Image.open(io.BytesIO(data)), chk, SAVE_SIZE)
                        a, z = (np.asarray(Image.open(p).convert("RGB"), dtype=float)
                                for p in (chk, os.path.join(root, "cocoai_extracted", name)))
                        diffs.append(np.abs(a - z).mean())
                        if len(diffs) == 20 and np.median(diffs) > 2:
                            raise SystemExit("[cocoai] numeracja obrazow nie zgadza sie ze zbiorem; przerwij i zglos")
                    continue
                size = image_size(data)
                if c[label] >= args.pairs or size is None or is_square(*size) != bool(label):
                    continue
                c[label] += 1
                gen = COCOAI_LABEL_B.get(int(ex["Label_B"]), "unknown")
                yield data, dict(uid=f"co_{i}", source="cocoai", label=label, generator=gen,
                                 model="coco" if label == 0 else gen, w=size[0], h=size[1]), out_dir, True, False

    for f in reversed(files):
        if min(c.values()) >= args.pairs:
            break
        path = fetch(COCOAI, f, None, os.path.join(args.work_dir, "_tmp"))
        rows += run_tasks(pool, tasks(path, offs[f]))
        os.remove(path)
        print(f"[cocoai] {f}: pary zdjecia {c[0]}, wygenerowane {c[1]}")
    if len(diffs) < 20:
        print(f"[UWAGA] kontrola numeracji COCOAI objela tylko {len(diffs)} obrazow")
    print(f"[cocoai] kontrola numeracji: mediana roznicy pikseli {np.median(diffs):.3f} (0 = identyczne)")
    save_part(out_dir, rows, os.path.join(parts, "co_done.tar"))
    open(os.path.join(out_dir, ".ok"), "w").close()


def build(args):
    parts = os.path.join(args.data_root, "size_test", "parts")
    os.makedirs(args.work_dir, exist_ok=True)
    with Pool(max(2, os.cpu_count() or 2)) as pool:
        build_cocoai(args, pool, parts)
        build_openfake(args, pool, parts)
    meta = load_meta(args)
    meta.to_csv(os.path.join(args.data_root, "size_test", "meta.csv"), index=False)
    print("\nGotowa probka:\n" + meta.groupby(["source", "label", "variant"]).size().to_string())


# --------------------------------------------------------------------------- #
# Predykcje
# --------------------------------------------------------------------------- #
def predict_all(args, meta):
    import torch
    from eval import predict
    from prepare_data import build_transforms
    from train import build_model
    out = os.path.join(args.data_root, "size_test")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = os.path.join(args.work_dir, "_manifest.csv")
    meta[["path", "label"]].to_csv(man, index=False)
    probs = {}
    for tag in args.tags:
        csv = os.path.join(out, f"predictions{tag}.csv")
        arch = "vit_small" if "vits" in tag else "efficientnet_b0"
        ck = os.path.join(args.data_root, "models", f"{arch}_best{tag}.pt")
        if os.path.exists(csv):
            old = pd.read_csv(csv)
            if len(old) == len(meta) and (old.path == meta.path).all():
                probs[tag] = old.prob.to_numpy()
                print(f"[{NAMES.get(tag, tag)}] predykcje wczytane z Drive")
                continue
        if not os.path.exists(ck):
            print(f"[{NAMES.get(tag, tag)}] brak {ck}, pomijam")
            continue
        t0 = time.time()
        ckpt = torch.load(ck, map_location=device, weights_only=True)
        size = ckpt.get("img_size", 224)
        model, (mean, std) = build_model(device, pretrained=False, arch=ckpt.get("arch", arch), img_size=size)
        model.load_state_dict(ckpt["model_state"])
        tf = build_transforms(size, ckpt.get("norm_mean", mean), ckpt.get("norm_std", std))[1]
        df = predict(model, man, tf, args.work_dir, args, device)
        df[["path", "label", "prob"]].to_csv(csv, index=False)
        probs[tag] = df.prob.to_numpy()
        print(f"[{NAMES.get(tag, tag)}] {len(df)} obrazow, {time.time() - t0:.0f}s ({device})")
    if not probs:
        raise SystemExit("Nie znaleziono zadnego modelu w models/")
    return probs


# --------------------------------------------------------------------------- #
# Statystyka
# --------------------------------------------------------------------------- #
def verdict(d, lo, hi, n):
    if n < MIN_N:
        return f"NIEROZSTRZYGNIETE (n<{MIN_N})"
    if d < -MARGIN and hi < 0:
        return "SPADEK"
    return "BRAK SPADKU" if lo > -MARGIN else "NIEROZSTRZYGNIETE"


def boot_mean_ci(x, n_boot, seed):
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return np.percentile(b, [2.5, 97.5])


def wauc(y, p, w):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p, sample_weight=w)


def paired(meta, correct, sel, a, b):
    """Poprawnosc w wersji a i b dla tych samych obrazow (0/1), w tej samej kolejnosci."""
    m = meta[sel].assign(ok=correct[sel.to_numpy()])
    t = m[m.variant.isin([a, b])].pivot(index="uid", columns="variant", values="ok")
    return t.dropna()[[a, b]] if {a, b} <= set(t.columns) else pd.DataFrame(columns=[a, b])


def matched_stats(y, ok, st, w=None):
    """(swoistosc, czulosc, zbalansowana trafnosc) w procentach; w=None -> bez dopasowania."""
    w = np.ones(len(y)) if w is None else w
    sp, re = (100 * np.average(ok[y == k], weights=w[y == k]) for k in (0, 1))
    return np.array([sp, re, (sp + re) / 2])


def matched_boot(y, oks, st, n_boot, seed):
    """Bootstrap w klasach; wagi liczone od nowa w kazdej probie. Zwraca {tag: [n_boot, 3] roznic (dopas - zwykle)}."""
    rng = np.random.default_rng(seed)
    g = [np.flatnonzero(y == k) for k in (0, 1)]
    out = {t: [] for t in oks}
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(x, len(x)) for x in g])
        w = match_weights(st[i], y[i])
        for t, ok in oks.items():
            out[t].append(matched_stats(y[i], ok[i], st[i], w) - matched_stats(y[i], ok[i], st[i]))
    return {t: np.array(v) for t, v in out.items()}


def md(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(object).to_numpy()])


def report(args, meta, probs):
    from sklearn.model_selection import cross_val_predict
    from sklearn.tree import DecisionTreeClassifier
    out = os.path.join(args.data_root, "size_test")
    ok = {t: ((p >= 0.5).astype(int) == meta.label.to_numpy()).astype(float) for t, p in probs.items()}
    of, co, real = meta.source == "openfake", meta.source == "cocoai", meta.label == 0
    big = of & real & meta.uid.isin(meta.uid[meta.variant == "ds1024"])
    tests = [  # nazwa, wybor obrazow, wersja badana, wersja odniesienia, glowny?
        ("Ksztalt, zdjecia OpenFake (kwadrat - kontrola)", of & real, "sq", "ctrl", True),
        ("Ksztalt, wygenerowane OpenFake (4:3 - kontrola)", of & ~real, "r43", "ctrl", True),
        ("Ksztalt, zdjecia COCOAI (kwadrat - kontrola)", co & real, "sq", "ctrl", True),
        ("Ksztalt, wygenerowane COCOAI (4:3 - kontrola)", co & ~real, "r43", "ctrl", True),
        ("Slad skalowania, duze zdjecia (przez 1024 - wprost)", big, "ds1024", "sq", True),
        ("Kwadrat - oryginal, zdjecia OpenFake", of & real, "sq", "orig", False),
        ("4:3 - oryginal, wygenerowane OpenFake", of & ~real, "r43", "orig", False),
        ("Kwadrat - oryginal, zdjecia COCOAI", co & real, "sq", "orig", False),
        ("4:3 - oryginal, wygenerowane COCOAI", co & ~real, "r43", "orig", False),
        ("Kwadrat 1024 - caly kwadrat, duze zdjecia", big, "sq1024", "sq", False),
    ]
    rows, diffs = [], {}
    fmt = lambda v: f"{v:+.2f}"
    for name, sel, a, b, main in tests:
        for t in probs:
            pr = paired(meta, ok[t], sel, a, b)
            if len(pr) < 2:
                continue
            d = 100 * (pr[a] - pr[b]).to_numpy()
            lo, hi = boot_mean_ci(d, args.n_boot, args.seed)
            diffs[name, t] = pd.Series(d, index=pr.index)
            rows.append(dict(test=name, model=NAMES.get(t, t), n=len(d), przed=f"{100 * pr[b].mean():.1f}",
                             po=f"{100 * pr[a].mean():.1f}", roznica=fmt(d.mean()), ci95=f"[{fmt(lo)}; {fmt(hi)}]",
                             wynik=verdict(d.mean(), lo, hi, len(d)), glowny=main))

    # --- dopasowane rozmiary ---
    pool = matching_pool(meta)
    idx = pool.index.to_numpy()
    y, st = pool.label.to_numpy(), strata(pool)
    w = match_weights(st, y)
    boot = matched_boot(y, {t: ok[t][idx] for t in probs}, st, args.n_boot, args.seed)
    name = "Dopasowane rozmiary OpenFake (zbalansowana trafnosc)"
    detail = []
    n_eff = int(min(ess(w[y == 0]), ess(w[y == 1])))        # efektywna liczebnosc mniejszej z klas
    for t in probs:
        nat, mat = matched_stats(y, ok[t][idx], st), matched_stats(y, ok[t][idx], st, w)
        lo, hi = np.percentile(boot[t], [2.5, 97.5], axis=0)
        d = mat - nat
        rows.append(dict(test=name, model=NAMES.get(t, t), n=n_eff, przed=f"{nat[2]:.1f}",
                         po=f"{mat[2]:.1f}", roznica=fmt(d[2]), ci95=f"[{fmt(lo[2])}; {fmt(hi[2])}]",
                         wynik=verdict(d[2], lo[2], hi[2], n_eff), glowny=True))
        p = probs[t][idx]
        detail.append(dict(model=NAMES.get(t, t), swoistosc=f"{nat[0]:.1f} -> {mat[0]:.1f}",
                           czulosc=f"{nat[1]:.1f} -> {mat[1]:.1f}",
                           AUC=f"{wauc(y, p, None):.3f} -> {wauc(y, p, w):.3f}"))
    # kontrola: drzewo widzace tylko rozmiar (predykcje spoza jego treningu, 5-krotna walidacja krzyzowa)
    X = np.c_[np.floor(np.log(pool[["w", "h"]].min(axis=1)) / np.log(1.1)), st % 50]
    tree = cross_val_predict(DecisionTreeClassifier(min_samples_leaf=20, random_state=args.seed), X, y,
                             cv=5, method="predict_proba")[:, 1]
    acc = ((tree >= 0.5) == y).mean()
    detail.append(dict(model="drzewo: tylko rozmiar", swoistosc="", czulosc="",
                       AUC=f"{wauc(y, tree, None):.3f} -> {wauc(y, tree, w):.3f}"))

    # --- porownanie architektur ---
    cmp_rows = []
    a, b = MAIN_PAIR
    if a in probs and b in probs:
        for n_ in dict.fromkeys(r["test"] for r in rows if r["glowny"]):
            if n_ == name:
                e = boot[b][:, 2] - boot[a][:, 2]
                pt = [matched_stats(y, ok[t][idx], st, w)[2] - matched_stats(y, ok[t][idx], st)[2] for t in (b, a)]
                d, (lo, hi) = pt[0] - pt[1], np.percentile(e, [2.5, 97.5])
            else:
                x = (diffs[n_, b] - diffs[n_, a]).to_numpy()
                d, (lo, hi) = x.mean(), boot_mean_ci(x, args.n_boot, args.seed)
            cmp_rows.append(dict(test=n_, roznica_zmian=fmt(d), ci95=f"[{fmt(lo)}; {fmt(hi)}]",
                                 wniosek="ViT traci wiecej" if hi < 0 else "EffNet traci wiecej" if lo > 0
                                 else "brak istotnej roznicy"))

    # --- Imagen: AUC wobec wszystkich zdjec i wobec zdjec o tych samych rozmiarach ---
    im = meta[of & (meta.variant == "orig") & ((meta.generator == "imagen") | (real & (meta.model == "laion")))]
    im_rows = []
    if im.label.nunique() == 2:
        yi, wi = im.label.to_numpy(), match_weights(strata(im), im.label.to_numpy())
        for t in probs:
            p = probs[t][im.index]
            if wi.sum():
                im_rows.append(dict(model=NAMES.get(t, t), n_imagen=int(yi.sum()),
                                    zdjecia_ESS=int(ess(wi[yi == 0])),
                                    AUC=f"{wauc(yi, p, None):.3f} -> {wauc(yi, p, wi):.3f}"))

    # --- swoistosc wg zrodla i rozmiaru, zgodnosc z dawnym testem, formaty plikow ---
    o = meta[meta.variant == "orig"]
    r0 = o[(o.source == "openfake") & (o.label == 0)]
    edges = [0, 432, 700, 1100, 2000, 10 ** 6]
    bins = pd.cut(r0[["w", "h"]].min(axis=1), edges, right=False,
                  labels=["<432", "432-699", "700-1099", "1100-1999", ">=2000"])
    by_size = []
    for (src, bn), ix in r0.groupby([r0.model, bins], observed=True).groups.items():
        by_size.append({"zrodlo": src, "krotszy bok": bn, "n": len(ix),
                        **{NAMES.get(t, t): f"{100 * ok[t][ix].mean():.1f}" for t in probs}})
    old = []
    for t in probs:
        f = os.path.join(args.data_root, "models", f"eval{t}", "predictions_test.csv")
        if os.path.exists(f):
            q = pd.read_csv(f)
            q = q[q.source == "openfake"]
            hit = (q.prob >= 0.5).astype(int) == q.label
            fk = o[(o.source == "openfake") & (o.label == 1) & (o.generator != "imagen")].index
            old.append({"model": NAMES.get(t, t), "swoistosc: dawny test": f"{100 * hit[q.label == 0].mean():.1f}",
                        "nowe LAION": f"{100 * ok[t][r0.index[r0.model == 'laion']].mean():.1f}",
                        "nowe Pexels": f"{100 * ok[t][r0.index[r0.model == 'pexels']].mean():.1f}",
                        "czulosc: dawny test": f"{100 * hit[q.label == 1].mean():.1f}",
                        "nowe wygenerowane": f"{100 * ok[t][fk].mean():.1f}"})
    ff = o.assign(klasa=np.where(o.label == 0, "zdjecia: " + o.model.astype(str), "wygenerowane"))
    fmts = ff.groupby(["source", "klasa"]).agg(n=("fmt", "size"), JPEG=("fmt", lambda s: f"{100 * (s == 'JPEG').mean():.0f}%"),
                                             jakosc_JPEG_mediana=("jpeg_q", lambda s: "" if s.isna().all() else f"{s.median():.0f}")
                                             ).reset_index()

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "wyniki.csv"), index=False)
    key = res[res.glowny]
    show = [c for c in res.columns if c != "glowny"]
    txt = ["# Test wplywu pierwotnego rozmiaru obrazow", "",
           f"Regula: SPADEK = roznica < -{MARGIN:g} pp i caly 95% CI < 0; BRAK SPADKU = caly CI > -{MARGIN:g} pp; "
           f"inaczej (albo przy n < {MIN_N}) NIEROZSTRZYGNIETE. Wartosci to odsetek poprawnych decyzji przy progu 0,5.", "",
           "## 1. Testy glowne", md(key[show]), "",
           "## 2. Czy ViT traci wiecej niz EfficientNet (224 px, seed 42)", md(pd.DataFrame(cmp_rows)) if cmp_rows else "brak pary modeli", "",
           "## 3. Dopasowane rozmiary, szczegoly (zwykle -> dopasowane)", md(pd.DataFrame(detail)),
           f"\nDrzewo: trafnosc {100 * acc:.1f}%, udzial wiekszej klasy {100 * max(y.mean(), 1 - y.mean()):.1f}%. "
           "Po dopasowaniu AUC drzewa powinno byc bliskie 0,5.", "",
           "## 4. Imagen wobec zdjec LAION (zwykle -> dopasowane)", md(pd.DataFrame(im_rows)) if im_rows else "za malo obrazow", "",
           "## 5. Swoistosc wg zrodla i krotszego boku", md(pd.DataFrame(by_size)), "",
           "## 6. Zgodnosc z dawnym testem (OpenFake)", md(pd.DataFrame(old)) if old else "brak predictions_test.csv", "",
           "## 7. Formaty plikow zrodlowych", md(fmts), "",
           "## 8. Porownania dodatkowe (zmienia sie takze kadr)", md(res[~res.glowny][show]), ""]
    txt = "\n".join(txt)
    with open(os.path.join(out, "raport.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("\n" + txt + f"\nZapisano: {out}/raport.md")


def main():
    args = parse_args()
    if not (args.build or args.eval):
        raise SystemExit("Podaj --build albo --eval")
    if args.build:
        build(args)
    if args.eval:
        os.makedirs(args.work_dir, exist_ok=True)
        meta = load_meta(args)
        if not len(meta):
            raise SystemExit("Brak probki na Drive. Najpierw uruchom --build")
        report(args, meta, predict_all(args, meta))


if __name__ == "__main__":
    main()
