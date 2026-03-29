<div align="center">

# House Price Predictor

Interactive ML web app for house price prediction with a clean Streamlit UI and one-click inference.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Model-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-2EA043?style=for-the-badge)](#license)

</div>

---

## Overview

This repository demonstrates a complete machine learning workflow:

1. Build features and target dataset.
2. Train and evaluate a regression pipeline.
3. Save model artifacts.
4. Serve predictions with a modern Streamlit interface.

The app is intentionally simple: provide inputs, click Predict House Price, and get an estimated value in USD with an approximate range.

---

## Quick Links

- Live Demo: [https://your-app-name.streamlit.app](https://house-price-predictor-vinybxtrgfovseb4qpfbns.streamlit.app/)
- Run App: streamlit run app.py
- Train Model: python src/train.py

---

## Feature Highlights

| Category | What You Get |
|---|---|
| UI/UX | Centered layout, polished styling, simple input flow |
| Prediction | Single button workflow with persistent result card |
| Inputs | Integer sliders for Average rooms and Average bedrooms |
| Output | USD estimate plus confidence range |
| Performance | Cached loading for model and metadata |
| ML Pipeline | StandardScaler + GradientBoostingRegressor |

---

## Project Structure

```text
house_price_predictor/
|- app.py
|- requirements.txt
|- README.md
|- src/
|  |- train.py
|- data/
|  |- features.csv
|  |- target.csv
|- models/
    |- pipeline.joblib
    |- feature_names.txt
    |- metrics.json
```

---

## Run Locally

### 1) Clone

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2) Create Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3) Install Dependencies

```bash
pip install -r requirements.txt
```

### 4) Train (Optional if artifacts already exist)

```bash
python src/train.py
```

### 5) Run App

```bash
streamlit run app.py
```

Open http://localhost:8501

---

## Model and Data

<details>
<summary><strong>Model configuration</strong></summary>

- Problem type: Regression
- Model: GradientBoostingRegressor
- Pipeline: StandardScaler -> GradientBoostingRegressor
- Artifacts:
  - models/pipeline.joblib
  - models/feature_names.txt
  - models/metrics.json

</details>

<details>
<summary><strong>Input features used by the app</strong></summary>

- MedInc
- HouseAge
- AveRooms
- AveBedrms
- Population
- AveOccup
- Latitude
- Longitude
- rooms_per_household
- bedrooms_per_room
- population_per_house

</details>

---

## Performance Snapshot

| Metric | Value |
|---|---:|
| R2 | 0.9672 |
| MAE | $17,502 |
| RMSE | $22,872 |
| MAPE | 11.98% |
| CV R2 (mean) | 0.9655 |
| CV R2 (std) | 0.0010 |

Source: models/metrics.json

---

## Deployment

### Streamlit Community Cloud

1. Push repository to GitHub.
2. Open https://share.streamlit.io.
3. Choose repository and branch main.
4. Set app file path to app.py.
5. Click Deploy.

---

## Important Note

The model is trained on California housing style data and predicts in USD.

- Great for ML learning, portfolio presentation, and deployment practice.
- Not intended as production pricing for other countries without retraining on local market data.

---

## Roadmap

- Add explainability panel (SHAP).
- Add stricter input validation rules.
- Add lightweight test suite for inference checks.
- Add CI checks for linting and smoke tests.

---

## License

MIT License
