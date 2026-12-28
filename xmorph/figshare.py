"""Convert local Cheng v7.3 MATLAB files into a fresh, grouped dataset."""

import argparse
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from PIL import Image


def convert(source, target):
    files = sorted(Path(source).rglob("*.mat"))
    if not files:
        raise ValueError("No .mat files found")
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    groups = {}
    for f in files:
        with h5py.File(f) as mat:
            d = mat["cjdata"]
            pid = (
                "".join(chr(int(c)) for c in d["PID"][()].ravel())
                .strip("\x00 ")
                .strip()
            )
            if not pid:
                raise ValueError("Missing PID")
            group = groups.setdefault(pid, "subject-%05d" % len(groups))
            c = {1: "meningioma", 2: "glioma", 3: "pituitary"}[
                int(d["label"][()].item())
            ]
            image = d["image"][()].T.astype(float)
            mask = d["tumorMask"][()].T > 0
        if (
            image.ndim != 2
            or mask.shape != image.shape
            or not mask.any()
            or not np.isfinite(image).all()
            or np.ptp(image) == 0
        ):
            raise ValueError("Invalid slice: " + f.name)
        base = target / c
        base.mkdir(exist_ok=True)
        sid = f.stem
        ip = base / (sid + "_image.png")
        if ip.exists():
            raise ValueError("Duplicate source ID " + sid)
        Image.fromarray(
            np.rint((image - image.min()) / np.ptp(image) * 255).astype("uint8")
        ).save(ip)
        Image.fromarray(mask.astype("uint8") * 255).save(base / (sid + "_mask.png"))
        rows.append((c, sid, group))
    pd.DataFrame(rows, columns=["class_name", "sample_id", "patient_id"]).to_csv(
        target / "patients.csv", index=False
    )
    print(len(rows), "images,", len(groups), "unique patient IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    a = parser.parse_args()
    convert(a.source, a.target)
