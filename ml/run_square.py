"""
6 biegow na zbiorze z kwadratem ze srodka: EfficientNet-B0 i ViT-S/16, 224 px, ziarna 42, 43, 44.

Kolejno: trening, ewaluacja, a po obu modelach z tym samym ziarnem porownanie (compare.py).
Po rozlaczeniu uruchom te sama komende: gotowe biegi sa pomijane, przerwany wznawia sie od ostatniej epoki.
Wszystko trafia do <data-root>/square224/models/, wiec stare modele i wyniki pozostaja bez zmian.
Hiperparametry takie same jak w biegach na starym zbiorze (_224 i _vits).

    !python ml/run_square.py               # wszystkie brakujace biegi
    !python ml/run_square.py --only eff_s42
"""
import argparse
import os
import subprocess
import sys

ML = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ML)
from build_square import ARCHIVE_NAME, SUBDIR, require_drive

ARCH = {
    "eff": ("efficientnet_b0", ["--img-size", "224"]),
    "vit": ("vit_small", ["--img-size", "224", "--lr", "1e-4", "--weight-decay", "0.05", "--warmup-epochs", "1"]),
}
RUNS = [f"{a}_s{s}" for s in (42, 43, 44) for a in ("eff", "vit")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/content/drive/MyDrive/ai-image-detector")
    p.add_argument("--local-root", default="/content/aidata_square_train")
    p.add_argument("--only", nargs="*", choices=RUNS, default=RUNS)
    p.add_argument("--allow-cpu", action="store_true", help="Tylko do prob: trening bez GPU trwalby dni")
    p.add_argument("--extra-train", nargs=argparse.REMAINDER, default=[], help="Dodatkowe flagi train.py (testy)")
    args = p.parse_args()
    require_drive(args.data_root)
    import torch
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("Brak GPU. Wlacz: Runtime -> Change runtime type -> T4 GPU i uruchom ponownie.")
    root = os.path.join(args.data_root, SUBDIR)
    if not os.path.exists(os.path.join(root, ARCHIVE_NAME)):
        raise SystemExit(f"Brak {root}/{ARCHIVE_NAME}. Najpierw: python ml/build_square.py")
    models = os.path.join(root, "models")
    common = ["--data-root", root, "--local-root", args.local_root]

    def call(script, *a):
        cmd = [sys.executable, "-u", os.path.join(ML, script), *a]
        print("\n$ " + " ".join(cmd[2:]), flush=True)
        if subprocess.run(cmd).returncode:
            raise SystemExit(f"{script} zakonczyl sie bledem; po usunieciu przyczyny uruchom te sama komende ponownie")

    done = lambda r: os.path.exists(os.path.join(models, f"eval_sq_{r}", "summary.csv"))
    for run in args.only:
        kind, seed = run.split("_s")
        arch, hyper = ARCH[kind]
        tag = f"_sq_{run}"
        if done(run):
            print(f"[{run}] gotowy, pomijam")
        else:
            resume = ["--resume"] if os.path.exists(os.path.join(models, f"last{tag}.pt")) else []
            call("train.py", *common, "--arch", arch, *hyper, "--seed", seed, "--tag", tag, *resume, *args.extra_train)
            call("eval.py", *common, "--arch", arch, "--tag", tag)
        a, b = f"eval_sq_eff_s{seed}", f"eval_sq_vit_s{seed}"
        if done(f"eff_s{seed}") and done(f"vit_s{seed}") and not os.path.exists(
                os.path.join(models, f"compare_{a}_vs_{b}", "summary.md")):
            call("compare.py", "--data-root", root, "--a", a, "--b", b, "--name-a", "EfficientNet-B0", "--name-b", "ViT-S/16")
    left = [r for r in RUNS if not done(r)]
    print("\nPozostale biegi: " + (", ".join(left) if left else "brak, komplet 6 biegow gotowy"))


if __name__ == "__main__":
    main()
