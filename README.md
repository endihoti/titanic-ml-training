# Titanic Survival — ML Training Pipeline

A Python training script that cleans the Titanic passenger data, engineers features, trains a Random Forest classifier and exports everything the [Titanic Survival API](https://github.com/endihoti/titanic-survival-api) needs to serve predictions.

**This repo trains the model → [titanic-survival-api](https://github.com/endihoti/titanic-survival-api) serves it.**

## Pipeline
1. **Cleaning:** fill missing `Age` and `Fare` with the median and missing `Embarked` with the most common port
2. **Feature engineering:**
   - `FamilySize` and `IsAlone`, from siblings/spouses and parents/children aboard
   - `Title`, extracted from the passenger's name (Mr, Mrs, Miss, Master, Other)
   - `AgeGroup` (Child → Senior) and `FareGroup` (fare quartiles)
3. **Encoding:** label-encode the categorical columns and save the encoders, so the API applies the exact same mapping
4. **Training:** Random Forest (`n_estimators=100`, `max_depth=10`) on a stratified 80/20 train/test split
5. **Evaluation:** accuracy, classification report, confusion matrix and feature-importance plot
6. **Export:** model, encoders and metadata, saved to `models/`

## Results
**Test accuracy: 81.6%** (179 held-out passengers, stratified split)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Did not survive | 0.83 | 0.88 | 0.85 |
| Survived | 0.79 | 0.71 | 0.75 |

Sex, fare, title and age are the most important features. The engineered `Title` feature ranks third.

<p>
  <img src="models/feature_importance.png" width="58%" alt="Feature importance">
  <img src="models/confusion_matrix.png" width="38%" alt="Confusion matrix">
</p>

## How to run
```bash
pip install -r requirements.txt
python train_model.py
```
The dataset (Kaggle "Titanic - Machine Learning from Disaster", `train.csv`, 891 passengers) is included at `data/titanic.csv`.

## Output (`models/`)
| File | Purpose |
|---|---|
| `titanic_model.joblib` | Trained Random Forest |
| `label_encoders.joblib` | Encoders for the categorical features |
| `model_metadata.json` | Feature names, accuracy, training date, preprocessing info |
| `sample_input.json` | Example passenger for testing the API |
| `feature_importance.png`, `confusion_matrix.png` | Evaluation plots |

Copy the `models/` folder into `titanic-survival-api` to serve the model.

## Tools
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib
