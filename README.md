# Loan Default Prediction API

![CI](https://github.com/tingouadjiojospin-bit/loan-default-api/actions/workflows/ci.yml/badge.svg)

A REST API that predicts the probability that a bank customer defaults on a loan.
The machine learning model (scikit-learn) is served with **FastAPI**, packaged with **Docker**, and tested automatically with **pytest** and **GitHub Actions** on every push.

**Tools:** Python, FastAPI, Pydantic, scikit-learn, Docker, pytest, GitHub Actions

## Try it online

**Live API:** https://loan-default-api-zo62.onrender.com/docs

Open the link, choose **POST /predict**, click **Try it out**, change the customer values and click **Execute**.
It is hosted on Render's free plan, so the first request after a period without traffic can take about a minute while the server wakes up.

## Quick start

With Docker:

~~~bash
docker build -t loan-default-api .
docker run -p 8000:8000 loan-default-api
~~~

Then open **http://localhost:8000/docs** for the interactive documentation (Swagger UI).

Without Docker:

~~~bash
pip install -r requirements.txt
python -m training.train            # trains the model and saves it in model/
uvicorn app.main:app --reload
~~~

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/model-info` | Model name, training date, cross-validation and test metrics |
| POST | `/predict` | Prediction for one customer |
| POST | `/predict/batch` | Predictions for up to 1,000 customers |

### Example

~~~bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "ed": 2, "employ": 8, "address": 6, "income": 45, "debtinc": 12.5, "creddebt": 1.8, "othdebt": 3.8}'
~~~

~~~json
{"default_probability": 0.5286, "predicted_default": true, "risk_level": "medium"}
~~~

| Field | Meaning | Allowed values |
|-------|---------|----------------|
| `age` | Age in years | 18 to 100 |
| `ed` | Education level (1 no high school, 2 high school, 3 some college, 4 college degree, 5 postgraduate) | 1 to 5 |
| `employ` | Years with the current employer | 0 to 60, not more than age |
| `address` | Years at the current address | 0 to 80, not more than age |
| `income` | Household income (thousands of $) | more than 0 |
| `debtinc` | Debt to income ratio (%) | 0 to 100 |
| `creddebt` | Credit card debt (thousands of $) | 0 or more |
| `othdebt` | Other debt (thousands of $) | 0 or more |

Invalid inputs (missing field, education level 7, more years of employment than age...) are rejected with a clear **422** error, before reaching the model.

**Risk level:** low (probability under 0.3), medium (0.3 to 0.6), high (0.6 and more). A customer is flagged as a likely default from 0.5.

## Model

- **Data:** 700 past bank customers with a known outcome (26% defaulted), 8 input columns. Same dataset as my [loan default analysis](https://github.com/tingouadjiojospin-bit/colab-git-assignment15-nj).
- **Features:** education one-hot encoded, plus 5 engineered ratios (total debt, credit card share of debt, debt per income, years employed / age, years at address / age), then standard scaling.
- **Model selection:** logistic regression and random forest compared with stratified 5-fold cross-validation (ROC AUC) on the training set. Both use class weights because defaults are the minority class.

| Model | CV ROC AUC |
|-------|------------|
| **Logistic Regression** | **0.846** |
| Random Forest | 0.817 |

**Test set (20%, never used for model choice):** ROC AUC **0.839**, accuracy 75.7%, recall on defaults **75.7%**, precision on defaults 52.8%.
The model favours recall: for a lender, missing a customer who will default usually costs more than reviewing a safe one.

The whole preprocessing is inside one scikit-learn `Pipeline`, so the API applies exactly the same transformations as during training.

## Design choices

- **The model is trained during the Docker build.** The saved model always matches the library versions installed in the image (no pickle version problems).
- **Pinned dependencies** in `requirements.txt` for reproducible builds.
- **The model is loaded once at startup** (FastAPI lifespan). If it is missing, the API fails immediately instead of failing on the first request.
- **The container runs as a non-root user** and has a Docker health check.
- **CI pipeline** (`.github/workflows/ci.yml`): install, train, run the 9 tests, then build the Docker image, start it and call `/health` and `/predict`.

## Project structure

~~~
├── app/
│   ├── main.py          # FastAPI app and endpoints
│   ├── schemas.py       # request / response models and validation (Pydantic)
│   ├── model.py         # model loading and prediction
│   └── features.py      # feature engineering shared with training
├── training/
│   └── train.py         # model comparison, evaluation and saving
├── tests/
│   └── test_api.py      # 9 API tests (pytest + FastAPI TestClient)
├── data/bank-loan.csv
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
~~~

## Tests

~~~bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
~~~

## Limitations

- The model is trained on only 700 customers, so it is a demonstration, not a production credit model.
- About half of the customers flagged as risky do not default (precision 53%). The threshold could be moved depending on the cost of each type of error.
- Credit decisions are regulated: a real model would need a fairness review by age and other groups (started in my analysis project) and human review of decisions.

## Author

**Jospin Ngouadjio** - [GitHub](https://github.com/tingouadjiojospin-bit) · [LinkedIn](https://www.linkedin.com/in/jospin-ngouadjio-06255618a)
