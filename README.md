# CoalPerm AI

**Explainable Ensemble ML for Rock Mass Permeability Prediction in Coalfields**

CoalPerm AI is a modular, research-oriented Streamlit multipage web application developed as a B.Tech final-year Computer Science and Engineering project. It integrates digital image processing, Gray-Level Co-occurrence Matrix (GLCM) texture quantification, lazy large-dataset exploration, supervised ensemble regression (when valid experimental labels exist), and SHAP-based Explainable AI.

---

## Core Scientific Principle

The selected image benchmark dataset — **DeepRock-SR** — contains 2D rock images (including coal) and 3D volumes, **but does not provide matched experimentally measured permeability labels**.

Accordingly, CoalPerm AI enforces strict scientific transparency:
- **No fabricated labels or experimental results** are ever generated or displayed.
- **Image analysis, texture analysis, and feature extraction** work fully independently of permeability labels.
- **Supervised permeability prediction & SHAP explainability** remain cleanly marked as *unavailable* until a scientifically valid sample-level CSV (`sample_id,permeability_m2`) matched to extracted features is supplied.
- **Detected edges and dark pixels** are always described as *candidate image features* and *intensity descriptors*, never claimed to be verified physical fractures or calibrated porosity without domain validation.

---

## Application Modules (Sidebar Navigation)

1. **Home Dashboard** — Project overview, live system/data/model status cards, quick navigation, technology stack, and pipeline workflow diagram.
2. **Dataset Explorer** — Recursive lazy SSD scanning for DeepRock-SR (~19 GB never loaded into RAM), manifest export (`manifest.csv`), dimension/extension statistics, search/filtering, pagination, sample-level grouping, and disk-cached thumbnails (plus individual image upload viewer in Cloud Mode).
3. **Image Analysis** — Interactive preprocessing (grayscale, resize, Gaussian/Median blur, NL-Means denoising, CLAHE/global histogram equalization, contrast/brightness), edge detection (Canny, Sobel, Laplacian), thresholding (Binary, Adaptive, Otsu), statistics, histogram, and downloadable PNG outputs.
4. **Fracture & Texture Analysis** — Candidate edge/contour detection, 8-connected components, edge-tangent orientation rose plot, GLCM texture descriptors (contrast, dissimilarity, homogeneity, energy, correlation), and metric explanations.
5. **Feature Extraction** — Automated sequential extraction (single-upload and local SSD batch modes) producing the canonical 13-column CSV schema (`features.csv`).
6. **Permeability Prediction** — Schema and sample-ID validation for `permeability_labels.csv`, sample-level group-aware splitting (`GroupShuffleSplit`), optional `log10` target transform, ensemble regressors (Random Forest, Extra Trees, Gradient Boosting, optional XGBoost), and honest unavailable state when labels are missing.
7. **Explainable AI** — SHAP `TreeExplainer` global feature importance, beeswarm summary plots, local contribution charts, and plain-language explanations when a trained model exists.
8. **Model Performance** — Real recorded MAE, RMSE, R², validation strategy, actual-vs-predicted plots, residual distributions, feature importance, model comparison, and JSON report download.
9. **About the Project** — Problem statement, motivation, objectives, methodology, system architecture, dataset details, limitations, and future scope.

---

## Technology Stack

- **App Framework:** Python 3.10+, Streamlit (multipage), HTML/CSS
- **Image Processing:** OpenCV (`opencv-python-headless`), NumPy, Pillow, scikit-image
- **Data & ML:** pandas, scikit-learn, XGBoost (optional), joblib
- **Explainable AI:** SHAP
- **Visualization:** Plotly, Matplotlib
- **Deployment:** GitHub + Streamlit Community Cloud

---

## Project Structure

```text
CoalPermAI/
├── Home.py
├── pages/
│   ├── 1_Dataset_Explorer.py
│   ├── 2_Image_Analysis.py
│   ├── 3_Fracture_Texture_Analysis.py
│   ├── 4_Feature_Extraction.py
│   ├── 5_Permeability_Prediction.py
│   ├── 6_Explainable_AI.py
│   ├── 7_Model_Performance.py
│   └── 8_About.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ui.py
│   ├── data_inventory.py
│   ├── image_processing.py
│   ├── texture_analysis.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── explainability.py
│   └── visualization.py
├── models/.gitkeep
├── assets/logo.png
├── reports/.gitkeep
├── tests/
│   ├── test_config.py
│   ├── test_image_processing.py
│   └── test_feature_extraction.py
├── .streamlit/config.toml
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

---

## Local Setup (Windows Workstation)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
   By default:
   ```env
   COALPERM_ENV=local
   COALPERM_DATA_DIR=D:\CoalPermAI_Data
   ```
4. **Place the DeepRock-SR dataset outside the repository:**
   - Official page: https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-215
   - DOI: https://doi.org/10.17612/s3m9-e024

   Expected local folder layout:
   ```text
   D:\CoalPermAI_Data\
   ├── DeepRock-SR\
   ├── processed\
   │   ├── manifest.csv
   │   ├── features.csv
   │   └── thumbnails\
   ├── labels\
   │   └── permeability_labels.csv
   └── reports\
   ```
5. **Run the application locally:**
   ```powershell
   streamlit run Home.py
   ```
6. **Run unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Supervised Model Training Requirements

To enable supervised training on the **Permeability Prediction** page in Local Mode:
1. Extract image features to `D:\CoalPermAI_Data\processed\features.csv` using **Feature Extraction**.
2. Provide a scientifically valid, experimentally measured CSV at `D:\CoalPermAI_Data\labels\permeability_labels.csv` with columns:
   ```csv
   sample_id,permeability_m2
   ```
3. Ensure at least **4 unique matched `sample_id` groups** exist so `GroupShuffleSplit` can separate physical rock samples across training and test sets without data leakage.

*Note:* If you run a pipeline test with synthetic labels, check **"Label run as synthetic pipeline test"** so all outputs carry explicit warnings and are never reported as real coalfield measurements.

---

## Cloud Deployment (Streamlit Community Cloud)

1. Push **only the repository code** to GitHub (`.gitignore` excludes `.venv/`, `.env`, datasets, large CSVs, thumbnails, and local reports).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `Home.py`.
3. Set the following in **App Settings → Secrets**:
   ```toml
   COALPERM_ENV = "cloud"
   ```
4. Cloud Mode automatically disables local Windows SSD access (`D:\CoalPermAI_Data`), keeps single-image upload analysis fully functional, and loads a trained model **only** if a small validated artifact (`models/best_model.joblib` + `models/model_metadata.json`) is intentionally deployed.

---

## Scientific Limitations

- DeepRock-SR provides rock imagery without matched permeability measurements.
- 2D image slices cannot directly measure 3D pore connectivity, tortuosity, or intrinsic rock mass permeability.
- Predictions from any trained model are research estimates and **not** certified mine-safety or operational engineering measurements.

