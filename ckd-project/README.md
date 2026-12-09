# CKD Risk Prediction: XGBoost (Flask + HTML/JS)

ITA0708 Machine Learning project: Bavani Sri M, Monisha K, Mohanapriya R.

```
ckd-project/
├── backend/
│   ├── app.py            # Flask API + serves the frontend
│   ├── train_model.py    # cleans data, trains XGBoost + baselines, saves model
│   ├── features.py       # the 24 input features (used by backend AND frontend form)
│   ├── requirements.txt
│   ├── data/             # put kidney_disease.csv here
│   └── model/            # created by train_model.py
└── frontend/
    ├── index.html  style.css  script.js
```

## 1. Get the dataset
Download the UCI **Chronic Kidney Disease** dataset (the Kaggle copy is `kidney_disease.csv`, 400 rows, 25 columns)
and save it as `backend/data/kidney_disease.csv`.

## 2. Set up (VS Code terminal, inside the project folder)
```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
In VS Code press `Ctrl+Shift+P` → "Python: Select Interpreter" → choose the `venv` one.

## 3. Train the model (once)
```bash
python train_model.py
```
Prints Accuracy / Precision / Recall / F1 / FPR for Decision Tree, Random Forest, SVM and XGBoost
(this fills your Result and Comparison slides with your real numbers).

## 4. Run the website
```bash
python app.py
```
Open http://127.0.0.1:5000

## API
| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | server + model status |
| GET | `/api/schema` | form fields (frontend builds the form from this) |
| GET | `/api/metrics` | model comparison + feature importance |
| POST | `/api/predict` | JSON of field values → probability, risk level, top factors |

## How it maps to your slides
- **Module 1**: `load_and_clean()` in `train_model.py` (strip junk, `?` → missing, encode categories, train/test split)
- **Module 2**: `GridSearchCV` over learning rate / depth / estimators; L1 + L2 regularization; feature importance
- **Module 3**: `/api/predict` (risk prediction + early-screening level) and `evaluate()` (metrics + model comparison)
- **Future scope** (web app) is already done by this project.
