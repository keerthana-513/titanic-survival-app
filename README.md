# 🚢 Titanic Survival Predictor

An interactive Streamlit web app that estimates the chance a Titanic passenger survived, based on ticket class, sex, age and fare.
Built for **InternCircle | Data Science & AI | Project 05**.

🔗 **Live app:**https://titanic-survival-app-uyatd7ywnyef87krtxlj27.streamlit.app/*(replace after deploying)*

## What it does
Choose a passenger's details with the selectbox, radio and sliders, press **Predict**, and the app shows the estimated survival probability with a short explanation.

## How it works
1. `train_model.py` loads the Titanic dataset (seaborn), drops rows with missing values (714 of 891 remain), and splits the data 80/20.
2. It trains a Decision Tree (`max_depth=4`, `random_state=42`) and saves it with `joblib` as `model.joblib`.
3. `app.py` loads the model once using `@st.cache_resource`, builds a one-row DataFrame in the same feature order (`pclass, sex, age, fare`) and calls `predict_proba`.
4. Missing model files and bad input show friendly messages instead of error traces.

## Model results
| Measure | Value |
|---|---|
| Baseline (always guess "died") | 59.4% |
| Test accuracy | 79.7% |
| Most important feature | Sex |

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `train_model.py` | Trains and saves the model |
| `model.joblib` | Saved Decision Tree model |
| `requirements.txt` | Packages needed to run or deploy |

## Run locally
```bash
pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

## Limitations
- Small dataset (714 passengers); accuracy is approximate.
- Only four features are used; family size, title and cabin are ignored.
- The model shows patterns in one historical event, not causes.
- Educational example only, not advice. The app collects no personal data.

## Tech stack
Python, pandas, scikit-learn, joblib, Streamlit
