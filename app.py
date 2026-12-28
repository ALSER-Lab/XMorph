"""Local research demo. Run with streamlit run app.py."""

import os
from tempfile import TemporaryDirectory
from pathlib import Path
import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from xmorph.demo import synthetic, segment
from xmorph.features import process_sample, FEATURE_NAMES

st.set_page_config(page_title="XMorph | Boundary explorer", layout="wide")
st.title("XMorph · Boundary explorer")
st.caption(
    "Research only · Use de-identified grayscale PNGs. Files are processed on the machine running this app."
)
mode = st.sidebar.radio(
    "Input", ["Synthetic example", "Image and mask", "Image and DeepLabV3"]
)
if mode == "Synthetic example":
    image, mask = synthetic(
        st.sidebar.slider("Contour irregularity", 0.0, 0.4, 0.14, 0.01)
    )
else:
    file = st.sidebar.file_uploader("8-bit MRI slice", type=["png"])
    if not file:
        st.info("Choose a de-identified PNG in the sidebar.")
        st.stop()
    image = Image.open(file)
    if image.mode != "L" or max(image.size) > 2048:
        st.error("Provide a grayscale 8-bit PNG up to 2048 px per side.")
        st.stop()
    if mode == "Image and mask":
        mf = st.sidebar.file_uploader("Binary mask", type=["png"])
        if not mf:
            st.stop()
        mask = Image.open(mf).convert("L")
    else:
        cp = os.getenv("XMORPH_SEG")
        if not cp:
            st.info(
                "Set XMORPH_SEG to an approved v2 segmentation checkpoint, or supply a mask."
            )
            st.stop()
        mask = segment(image, cp)
if mask.size != image.size or not set(np.unique(mask)).issubset({0, 1, 255}):
    st.error("Use a same-size binary mask.")
    st.stop()
region = np.asarray(mask) > 0
if not region.any() or region.all():
    st.error("No usable contour.")
    st.stop()
overlay = np.array(image.convert("RGB"))
overlay[region ^ binary_erosion(region)] = [255, 155, 49]
for col, item, title in zip(
    st.columns(3),
    [image, region.astype("uint8") * 255, overlay],
    ["Input", "Mask", "Boundary"],
):
    col.image(item, caption=title, width="stretch")
with TemporaryDirectory() as tmp:
    ip = Path(tmp) / "input.png"
    mp = Path(tmp) / "mask.png"
    image.save(ip)
    mask.save(mp)
    f, w, s, status = process_sample(ip, mp, "variance", 5, 1)
    if status != "ok":
        st.error(status)
        st.stop()
    st.subheader("Normalized radius along the contour")
    st.line_chart(
        pd.DataFrame({"Original": s, "IWBN": w}), color=["#457589", "#d77927"]
    )
    st.caption(
        "The variance-based weighting emphasizes local variation. The plot does not show disease probability."
    )
    path = os.getenv("XMORPH_MODEL")
    if path and mode != "Synthetic example":
        from xmorph.model import predict

        st.subheader("Research classifier · three tumor types only")
        st.bar_chart(pd.Series(predict(path, ip, f), name="Model score"))
    else:
        st.info("Feature exploration only. No classifier was run.")
    df = pd.DataFrame(
        {"Feature": FEATURE_NAMES, "Value": [f[k] for k in FEATURE_NAMES]}
    )
    st.download_button(
        "Download features", df.to_csv(index=False), "xmorph-features.csv", "text/csv"
    )
    st.dataframe(df, hide_index=True)
