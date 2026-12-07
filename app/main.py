"""FastAPI application: predicts the probability that a bank customer defaults on a loan."""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.responses import RedirectResponse

from app.model import LoanModel, get_model
from app.schemas import BatchRequest, BatchResponse, Customer, Prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()  # load the model once at startup, so a missing model fails fast
    yield


app = FastAPI(
    title="Loan Default Prediction API",
    version="1.0.0",
    description="Predicts the probability that a bank customer defaults on a loan. "
                "Model trained on 700 past customers (scikit-learn pipeline).",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info(model: LoanModel = Depends(get_model)):
    return model.metadata


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, model: LoanModel = Depends(get_model)):
    return model.predict([customer.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest, model: LoanModel = Depends(get_model)):
    return {"predictions": model.predict([c.model_dump() for c in request.customers])}
