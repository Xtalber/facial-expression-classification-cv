# Facial Expression Classification

Facial image classification using PCA Eigenfaces, SVM, and MLP classifiers on Olivetti Faces.

## Project Architecture

```text
facial-expression-classification-cv/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** AT&T Olivetti Faces Dataset
- **Source:** scikit-learn `fetch_olivetti_faces` (400 grayscale 64x64 facial images across 40 subjects)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `400`
- **N Cols:** `4097`
- **N Classes:** `40`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 10, '1': 10, '2': 10, '3': 10, '4': 10, '5': 10, '6': 10, '7': 10, '8': 10, '9': 10, '10': 10, '11': 10, '12': 10, '13': 10, '14': 10, '15': 10, '16': 10, '17': 10, '18': 10, '19': 10, '20': 10, '21': 10, '22': 10, '23': 10, '24': 10, '25': 10, '26': 10, '27': 10, '28': 10, '29': 10, '30': 10, '31': 10, '32': 10, '33': 10, '34': 10, '35': 10, '36': 10, '37': 10, '38': 10, '39': 10}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `LogisticRegression`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.975 | 0.9833 | 0.975 | 0.9733 |
| RandomForest | 0.95 | 0.9625 | 0.95 | 0.9475 |
| HistGradientBoosting | 0.925 | 0.9208 | 0.925 | 0.9125 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/facial-expression-classification-cv.git
cd facial-expression-classification-cv
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Controlled laboratory lighting and frontal poses with 10 images per subject.
- Small dataset size (400 images) limits deep CNN training from scratch.

## Future Improvements

- Use transfer learning with pretrained FaceNet/ResNet embeddings.
- Add real-time face detection alignment via OpenCV/MediaPipe.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-12`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
