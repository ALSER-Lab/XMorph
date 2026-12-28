"""Patient-held-out evaluation and independent final refit for local inference."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from xgboost import XGBClassifier
from .features import FEATURE_NAMES, process_sample
from .splits import manifest, folds, CLASSES, KEY


def embed(paths):
    import torch
    from torchvision import transforms, models
    from PIL import Image

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net.to(dev).eval()
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    items = []
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as im:
                items.append(
                    net(transform(im.convert("RGB"))[None].to(dev)).cpu().numpy()[0]
                )
    return np.stack(items)


def fit(x, y, deep=None):
    projection = {}
    if deep is not None:
        p = PCA(n_components=min(50, len(x) - 1, deep.shape[1]), random_state=42)
        x = np.column_stack((x, p.fit_transform(deep)))
        projection = dict(mean=p.mean_, components=p.components_)
    clf = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05, n_jobs=2, random_state=42
    )
    clf.fit(x, y)
    return clf, projection


def project(x, deep, p):
    if not p:
        return x
    return np.column_stack((x, (deep - p["mean"]) @ p["components"].T))


def train(root, out, fusion=False, n=5):
    root, out = Path(root), Path(out)
    d = manifest(root / "patients.csv")
    d = d[d.class_name != "non_tumor"].reset_index(drop=True)
    if set(d.class_name) != set(CLASSES[:3]):
        raise ValueError("All three tumor types required")
    fold = folds(d, n)
    paths = []
    rows = []
    for r in d.itertuples():
        if Path(r.sample_id).name != r.sample_id:
            raise ValueError("Invalid image ID")
        base = root / r.class_name
        path = base / (r.sample_id + "_image.png")
        f, _, _, status = process_sample(
            path, base / (r.sample_id + "_mask.png"), "variance", 5, 1
        )
        if status != "ok":
            raise ValueError(f"{path}: {status}")
        rows.append([f[k] for k in FEATURE_NAMES])
        paths.append(path)
    x = np.array(rows, float)
    if np.isinf(x).any():
        raise ValueError("Infinite features")
    y = np.array([CLASSES.index(c) for c in d.class_name])
    deep = embed(paths) if fusion else None
    prob = np.zeros((len(x), 3))
    for i in range(n):
        a, b = fold != i, fold == i
        clf, p = fit(x[a], y[a], deep[a] if fusion else None)
        prob[b] = clf.predict_proba(project(x[b], deep[b] if fusion else None, p))
    pred = prob.argmax(1)
    summary = dict(
        images=len(d),
        patients=d.patient_id.nunique(),
        folds=n,
        seed=42,
        mode="fusion" if fusion else "radiomics",
        features=FEATURE_NAMES,
        classes=list(CLASSES[:3]),
        image_accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
    )
    out.mkdir(parents=True, exist_ok=False)
    d["fold"] = fold
    d[list(CLASSES[:3])] = prob
    d.to_csv(out / "oof.csv", index=False)
    pd.DataFrame(x, columns=FEATURE_NAMES).to_csv(out / "features.csv", index=False)
    clf, p = fit(x, y, deep)
    clf.save_model(out / "model.json")
    if fusion:
        np.savez(out / "projection.npz", **p)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def predict(out, image, features):
    out = Path(out)
    meta = json.loads((out / "metrics.json").read_text())
    if meta["features"] != FEATURE_NAMES or meta["classes"] != list(CLASSES[:3]):
        raise ValueError("Incompatible model")
    x = np.array([[features[k] for k in FEATURE_NAMES]], float)
    if meta["mode"] == "fusion":
        with np.load(out / "projection.npz", allow_pickle=False) as p:
            x = project(x, embed([image]), dict(p))
    model = XGBClassifier()
    model.load_model(out / "model.json")
    probs = model.predict_proba(x)[0]
    return dict(zip(meta["classes"], map(float, probs)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root")
    a.add_argument("out")
    a.add_argument("--fusion", action="store_true")
    a.add_argument("--folds", type=int, default=5)
    args = a.parse_args()
    print(train(args.root, args.out, args.fusion, args.folds))
