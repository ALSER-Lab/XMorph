import numpy as np
import pytest
import pandas as pd
from xmorph.demo import synthetic
from xmorph.splits import *
from xmorph.model import train, predict, fit, project
from xmorph.features import process_sample, FEATURE_NAMES


@pytest.fixture
def data(tmp_path):
    rows = []
    for j, c in enumerate(CLASSES[:3]):
        (tmp_path / c).mkdir()
        for i in range(12):
            rows.append([c, str(i), f"{c}-{i//2}"])
            image, mask = synthetic(0.05 * j + 0.01 * i, i + j * 12)
            image.save(tmp_path / c / f"{i}_image.png")
            mask.save(tmp_path / c / f"{i}_mask.png")
    pd.DataFrame(rows, columns=KEY + ["patient_id"]).to_csv(
        tmp_path / "patients.csv", index=False
    )
    return tmp_path


def test_ids():
    assert flatten_ids({"test": {"a": ["1"], "b": ["1"]}}, "test") == {
        ("a", "1"),
        ("b", "1"),
    }


def test_groups(data):
    d = manifest(data / "patients.csv")
    f = folds(d, 3)
    assert d.assign(f=f).groupby("patient_id").f.nunique().max() == 1
    assert np.array_equal(f, folds(d, 3))


def test_missing(data):
    p = data / "patients.csv"
    d = pd.read_csv(p)
    d.loc[0, "patient_id"] = ""
    d.to_csv(p, index=False)
    with pytest.raises(ValueError):
        manifest(p)


def test_bad_split(data):
    d = manifest(data / "patients.csv")
    with pytest.raises(ValueError):
        folds(d, 10)


def test_projection():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(18, 3))
    deep = rng.normal(size=(18, 6))
    clf, p = fit(x, np.arange(18) % 3, deep)
    assert project(x, deep, p).shape == (18, 9)


def test_train(data):
    out = data / "out"
    assert train(data, out, n=3)["images"] == 36
    d = pd.read_csv(out / "oof.csv")
    assert d.groupby("patient_id").fold.nunique().max() == 1
    assert not d.duplicated(KEY).any()
    a = data / "glioma/0_image.png"
    b = data / "glioma/0_mask.png"
    f, w, s, status = process_sample(a, b, "variance", 5, 1)
    assert set(f) == set(FEATURE_NAMES) and len(f) == 36
    assert len(w) == len(s) == 256 and np.isclose(w.mean(), 1)
    assert np.isclose(sum(predict(out, a, f).values()), 1)


def test_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=30).run()
    assert not app.exception and len(app.dataframe[0].value) == 36


def test_segmentation_partitions(data):
    parts = create_split(data)
    ids = [flatten_ids(parts, k) for k in parts]
    assert len(set.union(*ids)) == sum(map(len, ids)) == 36
    df = manifest(data / "patients.csv")
    assignments = {pair: k for k in parts for pair in flatten_ids(parts, k)}
    df["partition"] = [assignments[pair] for pair in zip(df.class_name, df.sample_id)]
    assert df.groupby("patient_id").partition.nunique().max() == 1


def test_iwbn():
    from xmorph.features import compute_information_weights

    x = np.arange(256, dtype=float) % 13
    weights, _ = compute_information_weights(None, x, "variance", 5)
    assert np.all(weights > 0) and np.isclose(weights.mean(), 1)
    uniform, _ = compute_information_weights(None, np.ones(256), "variance", 5)
    assert np.allclose(uniform, 1)


def test_invalid_input(data):
    a = data / "glioma/0_image.png"
    b = data / "glioma/0_mask.png"
    from PIL import Image

    Image.new("L", (4, 4)).save(b)
    with pytest.raises(ValueError):
        process_sample(a, b, "variance", 5, 1)


def test_figshare(tmp_path):
    import h5py
    from xmorph.figshare import convert

    for i in [1, 2]:
        with h5py.File(tmp_path / f"{i}.mat", "w") as h:
            d = h.create_group("cjdata")
            d["label"] = [2]
            d["PID"] = [80, 54]
            d["image"] = np.arange(400).reshape(20, 20)
            d["tumorMask"] = np.eye(20)
    convert(tmp_path, tmp_path / "converted")
    d = manifest(tmp_path / "converted/patients.csv")
    assert (
        len(d) == 2 and d.patient_id.nunique() == 1 and set(d.class_name) == {"glioma"}
    )


@pytest.mark.parametrize("script", ["train", "train_v2", "train_unet"])
def test_loader_membership(data, script):
    # Execute only the original dataset loader with a lightweight base class.
    import ast, glob, os

    path = Path("xmorph") / (script + ".py")
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "BrainTumorDataset"
    )
    ns = dict(glob=glob, os=os, Dataset=object)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), ns)
    parts = create_split(data)
    for part in parts:
        keys = flatten_ids(parts, part)
        ds = ns["BrainTumorDataset"](data, sample_ids=keys)
        assert {(s["class_name"], s["sample_id"]) for s in ds.samples} == keys
        assert len(ds.samples) == len(keys)
