# Prodigy ML Studio
## 🚀 Live Demo

**Try Prodigy ML Studio here:**  
[Launch Prodigy ML Studio](https://appigy-6g3qhdedfq2t4brdzhuwz9.streamlit.app/)

A unified Streamlit dashboard featuring all five Prodigy InfoTech Machine Learning internship tasks.

An educational Streamlit dashboard that brings together five machine-learning internship task demonstrations in one application.

## Features

| Task | Module | Method / functionality |
|---|---|---|
| 1 | House Price Prediction | Multiple Linear Regression using living area, bedrooms and full bathrooms |
| 2 | Customer Segmentation | K-Means clustering using age, annual income and spending score |
| 3 | Cats vs Dogs Classification | CNN trained from the local labelled training and validation image folders |
| 4 | Hand Gesture Recognition | Image inference using the saved 10-class gesture CNN |
| 5 | Food Calorie Estimator | Approximate calorie calculation from a manually selected food and portion weight |

## Project structure

```text
prodigy/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── cats_dogs_cnn.keras
│   ├── hand_gesture_model.keras
│   └── gesture_classes.json
├── PRODIGY-ML-01/
├── PRODIGY-ML-02/
├── PRODIGY-ML-03/
├── PRODIGY-ML-04/
└── PRODIGY-ML-05/
```

The original task folders may contain notebooks and datasets used during development. Large raw datasets and local virtual-environment files are excluded from Git using `.gitignore`.

## Requirements

- Python 3.12 (recommended for the development environment)
- pip
- The packages listed in `requirements.txt`

## Setup on Windows PowerShell

Clone the repository:

```powershell
git clone https://github.com/sarthakjain047-glitch/prodigy.git
cd prodigy
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the dashboard:

```powershell
streamlit run app.py
```

## Dataset and model files

- **Task 1:** Place the Ames Housing `train.csv` in the project root, or in a `data` folder beside `app.py`.
- **Task 2:** Keep `clustered dataset.csv` at `PRODIGY-ML-02/clustered dataset.csv`.
- **Task 3:** Keep the labelled `train` and `val` image folders in the expected local dataset location under `PRODIGY-ML-03`. The dashboard provides a button to train and save `models/cats_dogs_cnn.keras`. The numeric-filename test images are not used for labelled test evaluation.
- **Task 4:** Keep `models/hand_gesture_model.keras` and `models/gesture_classes.json` in the `models` folder.
- **Task 5:** The calorie estimator uses a manual food selection and portion weight. It does not perform automatic food-image recognition.

Large datasets are not included in the GitHub repository. Download or place the required datasets locally before using the corresponding module. The trained model files in `models/` are included in the project repository.

## Notes and limitations

- This is an educational internship project, not a production system.
- Model metrics and predictions depend on the datasets, training process and input images.
- Task 3 reports validation performance; do not interpret it as independent test-set accuracy.
- Task 5 calorie values are approximate and can vary with ingredients, recipe and preparation.
- Keep the original attribution for reused datasets, notebooks and code. Clearly identify your own modifications.

## Author

Developed as a consolidated dashboard for Prodigy InfoTech machine-learning internship task demonstrations.
