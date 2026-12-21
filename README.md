# Student Performance Prediction

End-to-end machine learning system that, on **day 60** of a course, predicts who is at risk of failing or
withdrawing (classification), the average score on later assessments (regression), and the student's
study-behaviour group (clustering).

## Setup (Windows, Python 3.12)
    py -3.12 -m pip install -r requirements.txt

## Run the application
The trained models and the processed data are included, so no training is needed.

    py -3.12 -m streamlit run app.py

## Tests
    py -3.12 tests/test_app.py

Sample inputs (valid, unknown/missing values, negative value, missing column) are in `sample_inputs/`.

## Dataset
Open University Learning Analytics Dataset (OULAD): Kuzilek, Hlosta & Zdrahal (2017), licence CC BY 4.0.
Download: https://archive.ics.uci.edu/dataset/349/open%2Buniversity%2Blearning%2Banalytics%2Bdataset
The raw CSV files are too large for this repository. To rebuild everything, extract them into the **parent**
folder of this project, then:

    py -3.12 src/prepare.py
    py -3.12 src/ada_study.py
    py -3.12 src/train.py
    py -3.12 src/feature_selection.py
    py -3.12 src/clustering.py
    py -3.12 -m pip install nbformat nbclient ipykernel
    py -3.12 src/make_notebooks.py

(`ada_study.py` skips settings already saved in `results/`; delete `results/ada_study_*.csv` to repeat them.)

Feature meanings and targets: [DATA.md](DATA.md).

## Layout
| Folder | Content |
|---|---|
| `app.py` | Streamlit application |
| `src/` | data preparation, preprocessing pipeline, training, clustering, validation |
| `notebooks/` | EDA and modelling notebooks |
| `models/` | saved pipelines |
| `results/` | experiment tables and figures |
| `docs/` | project documentation (Word and PDF) and [demo video](docs/Demo_Video.mp4) |

## Bonus challenges
1. **Explainable AI:** global permutation importance and per-student input-replacement explanation.
2. **Automatic model selection:** best model per task chosen by cross-validation and saved in `models/meta.json`.
3. **Dynamic decision threshold:** slider with live precision, recall and confusion matrix.
3. **Dynamic decision threshold:** slider with live precision, recall and confusion matrix.

## Limitations
One UK distance-learning university (2013-2014). Sensitive attributes are inputs and fairness was not audited.
Predictions are associations to support an advisor, not decisions.

The project includes an interactive Streamlit application for student performance prediction, launched through app.py.
