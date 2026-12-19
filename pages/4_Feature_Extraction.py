"""Page 4 — Automated Single-Image & Local Batch Feature Extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import FEATURE_CSV_COLUMNS, STREAMLIT_UPLOAD_TYPES, get_config
from src.data_inventory import load_manifest
from src.feature_extraction import extract_batch_from_paths, extract_batch_from_uploads
from src.ui import (
    init_page,
    render_empty_state,
    render_page_header,
    render_scientific_notice,
)

init_page(page_title="Feature Extraction", page_icon="🧮")
render_page_header(
    "Automated Feature Extraction",
    "Extract canonical statistical, edge, and GLCM texture descriptors one image at a time and export CSV.",
)

cfg = get_config()

render_scientific_notice(
    "Extracted features quantify 2D image appearance only. Images are processed sequentially "
    "to keep memory usage low, avoiding loading the ~19 GB DeepRock-SR dataset into RAM."
)

# Extraction parameters shared across modes
with st.expander("Feature Extraction Parameters", expanded=False):
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        canny_low = st.slider("Canny low", 10, 200, 50, 5)
    with p2:
        canny_high = st.slider("Canny high", 20, 255, 150, 5)
    with p3:
        dark_thresh = st.slider("Dark pixel threshold", 10, 140, 64, 2)
    with p4:
        glcm_levels = st.select_slider("GLCM levels", options=[16, 32, 64], value=32)

st.caption("Canonical CSV columns: `" + "`, `".join(FEATURE_CSV_COLUMNS) + "`")

tab_upload, tab_local = st.tabs(["Upload Images", "Local Batch Processing (SSD)"])

# ---------------------------------------------------------------------------
# Tab 1: Upload one or multiple images (works in both local & cloud mode)
# ---------------------------------------------------------------------------
with tab_upload:
    uploads = st.file_uploader(
        "Select one or more rock/coal images",
        type=STREAMLIT_UPLOAD_TYPES,
        accept_multiple_files=True,
    )
    if uploads and st.button("Extract Features from Uploaded Images", type="primary"):
        payload = []
        for f in uploads:
            f.seek(0)
            payload.append((f.name, f.read()))

        prog = st.progress(0.0, text="Starting feature extraction...")

        def _up_cb(idx: int, total: int, fname: str) -> None:
            prog.progress(idx / max(1, total), text=f"Processing {idx}/{total}: {fname}")

        df_up, errs = extract_batch_from_uploads(
            payload,
            progress_callback=_up_cb,
            canny_low=canny_low,
            canny_high=canny_high,
            dark_threshold=dark_thresh,
            glcm_levels=glcm_levels,
        )
        prog.empty()
        st.session_state["last_upload_features_df"] = df_up
        st.session_state["last_upload_features_errors"] = errs

    df_up = st.session_state.get("last_upload_features_df")
    errs = st.session_state.get("last_upload_features_errors", [])

    if isinstance(df_up, pd.DataFrame) and not df_up.empty:
        st.success(f"Extracted features for {len(df_up)} image(s).")
        st.dataframe(df_up, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Extracted Features CSV",
            data=df_up.to_csv(index=False).encode("utf-8"),
            file_name="features.csv",
            mime="text/csv",
        )
        if cfg.is_local and cfg.features_path is not None:
            if st.button("Append Results to Local features.csv"):
                cfg.features_path.parent.mkdir(parents=True, exist_ok=True)
                if cfg.features_path.is_file():
                    existing = pd.read_csv(cfg.features_path)
                    combined = pd.concat([existing, df_up], ignore_index=True)
                    combined.to_csv(cfg.features_path, index=False)
                else:
                    df_up.to_csv(cfg.features_path, index=False)
                st.success(f"Saved to `{cfg.features_path}`.")

    if errs:
        st.warning(f"{len(errs)} image(s) failed during extraction:")
        st.dataframe(pd.DataFrame(errs), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: Local SSD batch processing (disabled in cloud mode)
# ---------------------------------------------------------------------------
with tab_local:
    if cfg.is_cloud:
        render_empty_state(
            "Local Batch Processing Disabled in Cloud Mode",
            "Full-dataset batch extraction runs only on your local workstation (COALPERM_ENV=local) "
            "to keep public cloud deployments fast and lightweight. Use the 'Upload Images' tab above "
            "to extract features for individual images.",
        )
    else:
        st.markdown(f"Output CSV path: `{cfg.features_path}`")
        if cfg.manifest_path is None or not cfg.manifest_path.is_file():
            render_empty_state(
                "Manifest Not Found",
                "Please scan your local DeepRock-SR directory on the Dataset Explorer page first "
                "so batch extraction can select and process indexed images sequentially.",
            )
        else:
            manifest_df = load_manifest(cfg.manifest_path)
            readable_df = manifest_df[manifest_df["processing_status"].astype(str) == "indexed"].reset_index(drop=True)
            st.info(f"{len(readable_df):,} readable image(s) available in manifest.")

            sample_limit = st.number_input(
                "Number of images to process in this batch (0 = all)",
                min_value=0,
                max_value=max(1, len(readable_df)),
                value=min(50, len(readable_df)) if len(readable_df) > 0 else 0,
                step=10,
            )

            sample_options = sorted(readable_df["sample_id"].dropna().astype(str).unique().tolist())
            selected_samples = st.multiselect(
                "Optional: restrict batch to specific sample_id(s)",
                options=sample_options,
            )

            target_df = readable_df.copy()
            if selected_samples:
                target_df = target_df[target_df["sample_id"].astype(str).isin(selected_samples)]
            if int(sample_limit) > 0:
                target_df = target_df.iloc[: int(sample_limit)]

            st.caption(f"Ready to extract **{len(target_df):,}** image(s) sequentially.")

            if len(target_df) > 0 and st.button("Run Batch Feature Extraction", type="primary"):
                prog = st.progress(0.0, text="Starting sequential batch extraction...")
                msg = st.empty()

                def _local_cb(idx: int, total: int, fname: str) -> None:
                    if total > 0 and (idx == 1 or idx == total or idx % max(1, total // 50) == 0):
                        prog.progress(idx / total, text=f"Extracting {idx:,}/{total:,}...")
                        msg.caption(f"Current image: `{fname}`")

                out_df, errors = extract_batch_from_paths(
                    target_df["image_path"].astype(str).tolist(),
                    sample_ids=target_df["sample_id"].astype(str).tolist(),
                    output_csv=cfg.features_path,
                    progress_callback=_local_cb,
                    canny_low=canny_low,
                    canny_high=canny_high,
                    dark_threshold=dark_thresh,
                    glcm_levels=glcm_levels,
                )
                prog.empty()
                msg.empty()

                if not out_df.empty:
                    st.success(f"Extracted {len(out_df):,} row(s) and saved to `{cfg.features_path}`.")
                    st.dataframe(out_df.head(50), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download features.csv",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="features.csv",
                        mime="text/csv",
                    )
                if errors:
                    st.warning(f"{len(errors)} unreadable or corrupt image(s) were skipped:")
                    st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)

        # Show existing saved features preview
        if cfg.features_path and cfg.features_path.is_file():
            st.markdown("---")
            st.markdown("#### Current Saved `features.csv` Preview")
            try:
                saved_df = pd.read_csv(cfg.features_path)
                st.caption(f"{len(saved_df):,} row(s) stored at `{cfg.features_path}`.")
                st.dataframe(saved_df.head(25), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Saved features.csv",
                    data=Path(cfg.features_path).read_bytes(),
                    file_name="features.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not read saved features.csv: {exc}")
