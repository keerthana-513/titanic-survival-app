# Titanic Survival Predictor (Streamlit)

An interactive web app that estimates the chance a Titanic passenger survived, based on ticket class, sex, age and fare. Built for InternCircle Project 05.

**Live app:** _paste your Streamlit link here_

## Files
| File | Purpose |
|---|---|
| `train_model.py` | Trains the Decision Tree and saves `model.joblib` |
| `model.joblib` | Saved model (loaded once with `@st.cache_resource`) |
| `app.py` | Streamlit interface |
| `requirements.txt` | Packages for deployment |

## Run locally
```bash
pip install -r requirements.txt
python train_model.py      # creates model.joblib
streamlit run app.py
```

## Notes
- Model: Decision Tree, `max_depth=4`, about 80% test accuracy (baseline 59%).
- Feature order is `pclass, sex, age, fare` in both training and the app.
- The model file is tied to the scikit-learn version. If deployment fails, re-run `train_model.py` and pin your local version in `requirements.txt`.
- Educational example only; no personal data is collected.
