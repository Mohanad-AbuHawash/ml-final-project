from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from src.config import STATIC_DIR
from src.predict import get_ui_options, predict_price

app = FastAPI(
    title="Used Car Price Predictor",
    description="Predicts UK used car prices across multiple trained ML models.",
    version="1.0.0",
)

# Ensure static/ exists so mounting works even before index.html is created
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CarInput(BaseModel):
    brand: str = Field(..., min_length=1, examples=["Audi"])
    model: str = Field(..., min_length=1, examples=["A3"])
    year: int = Field(..., ge=1996, le=2020, examples=[2019])
    transmission: str = Field(..., min_length=1, examples=["Manual"])
    mileage: int = Field(..., ge=0, le=500000, examples=[15000])
    fuelType: str = Field(..., min_length=1, examples=["Petrol"])
    tax: int = Field(..., ge=0, le=1000, examples=[145])
    mpg: float = Field(..., ge=10.0, le=500.0, examples=[51.4])
    engineSize: float = Field(..., ge=0.0, le=10.0, examples=[1.5])
    model_name: str | None = Field(
        default=None,
        description="Optional trained model name. Defaults to the best RMSE model.",
        examples=["random_forest"],
    )

    @model_validator(mode="after")
    def validate_engine_size(self) -> "CarInput":
        fuel = self.fuelType.strip()
        if self.engineSize == 0.0 and fuel != "Electric":
            raise ValueError("engineSize can only be 0.0 when fuelType is 'Electric'.")
        return self


class PredictionResponse(BaseModel):
    model: str
    predicted_price: float


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Frontend not found. Create static/index.html first.",
        )
    return FileResponse(index_file)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.get("/options")
def options() -> dict:
    try:
        return get_ui_options()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CarInput) -> dict:
    car_data = payload.model_dump(exclude={"model_name"})
    try:
        return predict_price(car_data, model_name=payload.model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc