import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tempfile import TemporaryDirectory
import streamlit as st
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from xmorph.demo import synthetic
from xmorph.features import process_sample, FEATURE_NAMES

st.set_page_config(page_title="XMorph | Boundary explorer", layout="wide")
st.title("XMorph · Boundary explorer")
st.caption("Synthetic example only · Explore how boundary irregularity affects IWBN. No patient data or diagnostic prediction.")
image, mask = synthetic(st.sidebar.slider("Contour irregularity", 0.0, 0.4, 0.14, 0.01))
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
    df = pd.DataFrame(
        {"Feature": FEATURE_NAMES, "Value": [f[k] for k in FEATURE_NAMES]}
    )
    st.download_button(
        "Download features", df.to_csv(index=False), "xmorph-features.csv", "text/csv"
    )
    st.dataframe(df, hide_index=True)
