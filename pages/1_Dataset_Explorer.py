"""Page 1 — Dataset Explorer (DeepRock-SR lazy indexing & cloud upload viewer)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    DEEPROCK_SR_DOI,
    DEEPROCK_SR_NAME,
    DEEPROCK_SR_URL,
    STREAMLIT_UPLOAD_TYPES,
    ensure_local_directories,
    get_config,
)
from src.data_inventory import (
    build_manifest,
    get_or_create_thumbnail,
    load_manifest,
    summarize_manifest,
)
from src.image_processing import ImageLoadError, format_bytes, load_uploaded_file
from src.ui import (
    init_page,
    render_empty_state,
    render_metric_card,
    render_page_header,
    render_scientific_notice,
)
from src.visualization import plot_extension_distribution

init_page(page_title="Dataset Explorer", page_icon="🗂️")
render_page_header(
    "Dataset Explorer",
    f"Lazy indexing, metadata inventory, filtering, and preview for {DEEPROCK_SR_NAME}.",
)

cfg = get_config()

st.markdown(
    f"**Dataset:** {DEEPROCK_SR_NAME} &nbsp;|&nbsp; "
    f"[Official Portal]({DEEPROCK_SR_URL}) &nbsp;|&nbsp; "
    f"[DOI: 10.17612/s3m9-e024]({DEEPROCK_SR_DOI})"
)

render_scientific_notice(
    "DeepRock-SR images remain exclusively on your local SSD (~19 GB) and are never loaded "
    "entirely into RAM or uploaded to GitHub/Streamlit Cloud. Note that DeepRock-SR does not "
    "provide matching permeability labels for supervised regression."
)


@st.cache_data(show_spinner=False)
def _cached_load_manifest(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return load_manifest(path_str)


# ---------------------------------------------------------------------------
# Cloud Mode — never touch local Windows SSD paths
# ---------------------------------------------------------------------------
if cfg.is_cloud:
    render_empty_state(
        "Cloud Mode Active — Local Dataset Unavailable",
        "Public deployments on Streamlit Community Cloud do not mount D:\\CoalPermAI_Data "
        "or store the ~19 GB DeepRock-SR archive. Upload individual coal or rock images below "
        "to inspect metadata, or switch to Local Mode on your workstation for full indexing.",
    )
    uploaded = st.file_uploader(
        "Upload individual rock/coal images to inspect",
        type=STREAMLIT_UPLOAD_TYPES,
        accept_multiple_files=True,
    )
    if uploaded:
        rows = []
        cols = st.columns(3)
        for idx, file in enumerate(uploaded):
            try:
                rgb, meta = load_uploaded_file(file)
                rows.append(
                    {
                        "filename": meta["filename"],
                        "format": meta["format"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "color_mode": meta["color_mode"],
                        "file_size": meta["file_size_human"],
                    }
                )
                with cols[idx % 3]:
                    st.image(rgb, caption=f"{meta['filename']} ({meta['width']}×{meta['height']})", use_container_width=True)
            except ImageLoadError as exc:
                st.error(str(exc))
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.stop()

# ---------------------------------------------------------------------------
# Local Mode — recursive SSD indexing & lazy manifest explorer
# ---------------------------------------------------------------------------
with st.expander("Local Dataset Directory & Indexing Controls", expanded=True):
    col_dir, col_limit = st.columns([3, 1])
    with col_dir:
        default_dir = str(cfg.raw_dir) if cfg.raw_dir else r"D:\CoalPermAI_Data\DeepRock-SR"
        dataset_dir_input = st.text_input(
            "Local dataset folder path",
            value=default_dir,
            help="Folder containing DeepRock-SR image files (.png, .jpg, .jpeg, .tif, .tiff, .bmp).",
        )
    with col_limit:
        max_files_opt = st.number_input(
            "Max files (0 = all)",
            min_value=0,
            max_value=500000,
            value=0,
            step=100,
            help="Set a positive cap for a quick trial scan, or 0 to index every supported image.",
        )

    btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 2.6])
    with btn_col1:
        scan_clicked = st.button("Scan & Build Manifest", type="primary", use_container_width=True)
    with btn_col2:
        if st.button("Create Data Folders", use_container_width=True):
            try:
                created = ensure_local_directories(cfg)
                st.success(f"Verified {len(created)} local directories under {cfg.data_dir}.")
            except Exception as exc:
                st.error(f"Could not create directories: {exc}")
    with btn_col3:
        st.caption(f"Manifest destination: `{cfg.manifest_path}`")

    if scan_clicked:
        target_dir = Path(dataset_dir_input.strip())
        if not target_dir.is_dir():
            st.error(
                f"Directory not found: `{target_dir}`. Place the DeepRock-SR dataset at that location "
                "or enter the correct local SSD path."
            )
        else:
            progress = st.progress(0.0, text="Discovering image files recursively...")
            status_text = st.empty()

            def _cb(idx: int, total: int, fname: str) -> None:
                if total > 0 and (idx == 1 or idx == total or idx % max(1, total // 100) == 0):
                    progress.progress(idx / total, text=f"Indexing {idx:,}/{total:,} images...")
                    status_text.caption(f"Inspecting header: `{fname}`")

            try:
                cap = int(max_files_opt) if int(max_files_opt) > 0 else None
                manifest_df = build_manifest(
                    target_dir,
                    output_csv=cfg.manifest_path,
                    max_files=cap,
                    progress_callback=_cb,
                )
                progress.empty()
                status_text.empty()
                st.success(
                    f"Indexed {len(manifest_df):,} image(s) and saved manifest to `{cfg.manifest_path}`."
                )
                _cached_load_manifest.clear()
            except Exception as exc:
                progress.empty()
                status_text.empty()
                st.error(f"Failed while scanning dataset: {exc}")

# Load existing manifest
manifest_path = cfg.manifest_path
if manifest_path is None or not manifest_path.is_file():
    render_empty_state(
        "Dataset Not Indexed Yet",
        f"No manifest file was found at {manifest_path}. Once DeepRock-SR (or a local rock image "
        "directory) is present on your SSD, click 'Scan & Build Manifest' above to generate the inventory.",
    )
    st.stop()

df = _cached_load_manifest(str(manifest_path), manifest_path.stat().st_mtime)
if df.empty:
    render_empty_state(
        "Manifest Is Empty",
        "The manifest file exists but contains zero supported image records. Verify that the selected "
        "directory contains PNG, JPG, JPEG, TIFF, or BMP images.",
    )
    st.stop()

summary = summarize_manifest(df)

# KPI summary cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("Indexed Images", f"{summary['total_images']:,}", f"{summary['readable_images']:,} readable")
with k2:
    render_metric_card("Total File Size", format_bytes(int(summary["total_size_bytes"])))
with k3:
    render_metric_card("Unique Samples", f"{summary['unique_samples']:,}", "Grouped by sample_id")
with k4:
    avg_dim = (
        f"{summary['avg_width']:.0f} × {summary['avg_height']:.0f} px"
        if summary["avg_width"] is not None
        else "N/A"
    )
    render_metric_card("Avg Dimensions", avg_dim, f"{summary['unreadable_images']:,} unreadable")

# Charts & Dimension Summary
chart_col, stats_col = st.columns([1.15, 1])
with chart_col:
    if summary["extension_counts"]:
        st.plotly_chart(plot_extension_distribution(summary["extension_counts"]), use_container_width=True)
with stats_col:
    st.markdown('<div class="cp-card"><h4>Image Dimension Statistics</h4>', unsafe_allow_html=True)
    dim_rows = [
        {"Metric": "Width (min / avg / max)", "Value": f"{summary['min_width']} / {summary['avg_width']:.1f} / {summary['max_width']} px" if summary["avg_width"] is not None else "N/A"},
        {"Metric": "Height (min / avg / max)", "Value": f"{summary['min_height']} / {summary['avg_height']:.1f} / {summary['max_height']} px" if summary["avg_height"] is not None else "N/A"},
        {"Metric": "Readable files", "Value": f"{summary['readable_images']:,}"},
        {"Metric": "Unreadable / corrupt", "Value": f"{summary['unreadable_images']:,}"},
        {"Metric": "Total archive size", "Value": format_bytes(int(summary["total_size_bytes"]))},
    ]
    st.dataframe(pd.DataFrame(dim_rows), hide_index=True, use_container_width=True)
    st.download_button(
        "Download Manifest CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="manifest.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# Search, Filter & Sample Grouping
st.markdown("### Browse Indexed Images")
f1, f2, f3, f4 = st.columns([2, 1, 1.2, 1])
with f1:
    search_term = st.text_input("Search filename, sample ID, or path", placeholder="e.g. coal, CORE_001...")
with f2:
    all_exts = sorted(df["extension"].dropna().astype(str).unique().tolist())
    sel_ext = st.multiselect("Extensions", options=all_exts, default=all_exts)
with f3:
    status_opts = ["All", "indexed", "unreadable/error"]
    sel_status = st.selectbox("Status filter", options=status_opts)
with f4:
    page_size = st.selectbox("Rows per page", options=[12, 24, 48, 96], index=0)

filtered = df.copy()
if sel_ext:
    filtered = filtered[filtered["extension"].isin(sel_ext)]
if sel_status == "indexed":
    filtered = filtered[filtered["processing_status"].astype(str) == "indexed"]
elif sel_status == "unreadable/error":
    filtered = filtered[filtered["processing_status"].astype(str) != "indexed"]
if search_term.strip():
    q = search_term.strip().lower()
    mask = (
        filtered["filename"].astype(str).str.lower().str.contains(q, na=False)
        | filtered["sample_id"].astype(str).str.lower().str.contains(q, na=False)
        | filtered["image_path"].astype(str).str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]

total_filtered = len(filtered)
st.caption(f"Showing **{total_filtered:,}** matching record(s) out of {len(df):,}.")

if total_filtered == 0:
    st.info("No images match the current filter criteria.")
    st.stop()

num_pages = max(1, math.ceil(total_filtered / page_size))
page_num = st.number_input("Page", min_value=1, max_value=num_pages, value=1, step=1)
start_idx = (page_num - 1) * page_size
end_idx = min(start_idx + page_size, total_filtered)
page_df = filtered.iloc[start_idx:end_idx]

tab_table, tab_gallery, tab_samples = st.tabs(["Manifest Table", "Thumbnail Preview", "Sample-Level Groups"])

with tab_table:
    st.dataframe(page_df, use_container_width=True, hide_index=True)

with tab_gallery:
    max_gallery = min(len(page_df), 12)
    if len(page_df) > 12:
        st.caption("Showing first 12 thumbnails on this page to keep memory usage low.")
    g_cols = st.columns(4)
    for idx, (_, row) in enumerate(page_df.iloc[:max_gallery].iterrows()):
        with g_cols[idx % 4]:
            thumb = get_or_create_thumbnail(
                str(row["image_path"]),
                thumbnails_dir=cfg.thumbnails_dir,
                size=(320, 320),
            )
            if thumb is not None:
                st.image(thumb, caption=f"{row['filename']}\n({row['sample_id']})", use_container_width=True)
            else:
                st.warning(f"Unavailable:\n{row['filename']}")

with tab_samples:
    grouped = (
        filtered.groupby("sample_id", dropna=False)
        .agg(
            image_count=("filename", "count"),
            total_size_bytes=("file_size_bytes", "sum"),
            readable_count=("processing_status", lambda s: int((s.astype(str) == "indexed").sum())),
        )
        .reset_index()
        .sort_values("image_count", ascending=False)
    )
    grouped["total_size"] = grouped["total_size_bytes"].apply(lambda b: format_bytes(int(b)))
    st.dataframe(
        grouped[["sample_id", "image_count", "readable_count", "total_size"]],
        use_container_width=True,
        hide_index=True,
    )

