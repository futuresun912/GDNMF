"""Prepare the five public Table 1 datasets for MATLAB / Octave.

Requires Python >= 3.8, NumPy and SciPy >= 1.5.
These are shape-matched releases. The authors did not publish input hashes.
ARface uses 560 features per Table 1. The supplement lists 928. Caltech
uses its 928-dimensional LBP view. All samples retain their original order.
"""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat


@dataclass(frozen=True)
class Source:
    name: str
    samples: int
    features: int
    classes: int
    url: str
    sha256: str


BASE = "https://raw.githubusercontent.com/"
KBS = BASE + "liuyanfang023/KBS-RNE/1078a72821527ab47354de53d6dc07b760354ac0/"
SOURCES = {
    "Y": Source("Yale", 165, 1024, 15, KBS + "Yale_32x32.mat",
                "394e7f1175afb443e46e967bef7dd9febd8a431fcf58111baf2b97abb96f97ed"),
    "O": Source("COIL20", 1440, 1024, 20, KBS + "COIL20.mat",
                "253998b880c0501fb77d94b37454e5497fe70c6f628ff6af2c921c4b5d366215"),
    "C": Source("Caltech101-20", 2386, 928, 20,
                BASE + "Jeaninezpp/SMVSC/30885d612ca9368c54d910875b841ddafd2b3af2/"
                "Caltech101-20.mat",
                "5082417b3499a0d5c7aedb781c5ae4b20345015b272a8080f6a2bf099336ce09"),
    "AR": Source("ARface", 3120, 560, 120,
                 BASE + "hiroyuki-kasai/NMFLibrary/ed44132dfe1b5495df685006b42259f0bd16bea3/"
                 "data/AR_Face_img_28x20_downloaded.mat",
                 "9fdfed70ee0fc6f32cd7a14bca7e8cdc24ef7e75122db6cf1f0e3df04d7cda49"),
    "P27": Source("CMUPIE", 2856, 1024, 68,
                  BASE + "trigeorgis/Deep-Semi-NMF/832ec98f2a0df09c7d2f49474e7c2b8c99a7986c/"
                  "data/PIE_pose27.mat",
                  "035fdd73d5f4234d958b3c88f20bd8aae3871080246139896a23e61487134680"),
}


def verify(path, source):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {source.sha256}")


def fetch(source, cache_dirs, offline):
    """Look up an exact input file, or download it into the last cache."""
    name = source.url.rsplit("/", 1)[-1]
    for folder in cache_dirs:
        path = folder / name
        if path.is_file():
            verify(path, source)
            return path
    if offline:
        raise FileNotFoundError(f"{name} was not found in {cache_dirs}")
    path = cache_dirs[-1] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / name
        # A transient failure must not leave a truncated file in the cache.
        for attempt in range(3):
            try:
                with urlopen(source.url, timeout=120) as response, partial.open("wb") as out:
                    shutil.copyfileobj(response, out)
                break
            except HTTPError as exc:
                if attempt == 2 or exc.code not in {408, 500, 502, 503, 504}:
                    raise
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        verify(partial, source)
        partial.replace(path)
    return path


def convert(key, path):
    """Return a p-by-n single matrix X and a 1-by-n double row y in 1..K."""
    source = SOURCES[key]
    if key == "AR":
        d = loadmat(path, variable_names=["AllSet"], simplify_cells=True)["AllSet"]
        x, labels = d["X"].T, d["y"]
    elif key == "P27":
        d = loadmat(path, variable_names=["fea", "gnd"])
        x, labels = d["fea"], d["gnd"]
    else:
        d = loadmat(path, variable_names=["X", "Y", "feanames"])
        x, labels = d["X"], d["Y"]
        if key == "C":
            if d["feanames"][0, 5].item() != "lbp":
                raise ValueError("Expected LBP in Caltech101-20 view 6")
            x = x[5, 0]

    if x.shape != (source.samples, source.features) or labels.size != source.samples:
        raise ValueError(f"{source.name}: invalid shapes {x.shape} and {labels.shape}")
    if not np.isrealobj(x) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError(f"{source.name}: non-finite, negative or complex features")
    if not np.isrealobj(labels) or not np.isfinite(labels).all():
        raise ValueError(f"{source.name}: invalid labels")
    levels, codes, counts = np.unique(labels.ravel(), return_inverse=True, return_counts=True)
    if levels.size != source.classes or (key != "C" and counts.min() != counts.max()):
        raise ValueError(f"{source.name}: unexpected class frequencies {counts}")
    X = x.T.astype(np.float32)
    scale = X.max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{source.name}: invalid single-precision scale")
    X /= scale
    y = (codes + 1).astype(np.float64).reshape(1, -1)
    return X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data",
                        help="Output directory (default: repository data/)")
    parser.add_argument("--cache", type=Path, action="extend", nargs="+", default=[],
                        help="Existing raw input directories, searched before OUT/raw")
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    parser.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES),
                        help="Dataset codes to prepare (default: all five)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    caches = args.cache + [args.out / "raw"]
    for key in args.only:
        source = SOURCES[key]
        path = fetch(source, caches, args.offline)
        X, y = convert(key, path)
        target = args.out / f"{key}.mat"
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            partial = Path(tmp) / target.name
            savemat(partial, {"X": X, "y": y})
            partial.replace(target)
        print(f"{source.name}: verified {path.name}, {X.shape}, {source.classes} classes -> {target}")


if __name__ == "__main__":
    main()
