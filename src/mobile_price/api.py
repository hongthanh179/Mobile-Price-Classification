from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_LABELS = {
    "svm": "Linear SVM ",
    "random_forest": "Random Forest",
}

PRICE_DESCRIPTIONS = {
    0: (
        "Mức 0 — Phân khúc phổ thông",
        "Thiết bị có cấu hình cơ bản, phù hợp nhu cầu nghe gọi và các tác vụ nhẹ.",
    ),
    1: (
        "Mức 1 — Phân khúc tầm trung",
        "Thiết bị cân bằng giữa hiệu năng và chi phí, đáp ứng tốt nhu cầu sử dụng hằng ngày.",
    ),
    2: (
        "Mức 2 — Phân khúc cận cao cấp",
        "Thiết bị sở hữu cấu hình mạnh, màn hình độ phân giải cao và bộ nhớ lớn.",
    ),
    3: (
        "Mức 3 — Phân khúc cao cấp (Flagship)",
        "Thiết bị đầu bảng với dung lượng RAM, pin và thông số phần cứng vượt trội.",
    ),
}

MODEL_CANDIDATES = {
    "svm": ["best_svm_model.joblib", "svm_model.joblib", "linear_svm_model.joblib"],
    "random_forest": [
        "random_forest_model.joblib",
        "best_rf_model.joblib",
        "rf_model.joblib",
        "best_random_forest_model.joblib",
    ],
}

SCALER_CANDIDATES = ["scaler.joblib", "standard_scaler.joblib"]


class MobileSpecifications(BaseModel):
    battery_power: int = Field(..., ge=500, le=5000)
    blue: int = Field(..., ge=0, le=1)
    clock_speed: float = Field(..., ge=0.1, le=5.0)
    dual_sim: int = Field(..., ge=0, le=1)
    fc: int = Field(..., ge=0, le=100)
    four_g: int = Field(..., ge=0, le=1)
    int_memory: int = Field(..., ge=1, le=2048)
    m_dep: float = Field(..., ge=0.1, le=2.0)
    mobile_wt: int = Field(..., ge=50, le=500)
    n_cores: int = Field(..., ge=1, le=16)
    pc: int = Field(..., ge=0, le=200)
    px_height: int = Field(..., ge=1, le=5000)
    px_width: int = Field(..., ge=1, le=5000)
    ram: int = Field(..., ge=128, le=32768)
    sc_h: int = Field(..., ge=1, le=30)
    sc_w: int = Field(..., ge=1, le=30)
    talk_time: int = Field(..., ge=1, le=100)
    three_g: int = Field(..., ge=0, le=1)
    touch_screen: int = Field(..., ge=0, le=1)
    wifi: int = Field(..., ge=0, le=1)


def build_feature_frame(specifications: MobileSpecifications) -> pd.DataFrame:
    data = specifications.model_dump()
    data["px_area"] = data["px_height"] * data["px_width"]
    data["sc_area"] = data["sc_h"] * data["sc_w"]
    return pd.DataFrame([data])


def _resolve_artifact_path(candidates: list[str], artifact_label: str) -> Path:
    for filename in candidates:
        candidate_path = MODELS_DIR / filename
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(
        f"Không tìm thấy {artifact_label} trong thư mục {MODELS_DIR} (đã thử: {', '.join(candidates)})"
    )


def load_artifacts(model_name: str = "svm"):
    if model_name not in MODEL_CANDIDATES:
        raise ValueError(f"Mô hình không hợp lệ: {model_name}")

    model_path = _resolve_artifact_path(MODEL_CANDIDATES[model_name], f"mô hình '{model_name}'")
    scaler_path = _resolve_artifact_path(SCALER_CANDIDATES, "bộ chuẩn hóa scaler")

    classifier = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return classifier, scaler


app = FastAPI(
    title="Mobile Price Classification API",
    description="API dự đoán 4 phân khúc giá điện thoại từ 20 thông số phần cứng",
    version="1.0.0",
)


@app.get("/")
def root() -> dict:
    return {"message": "Mobile Price Classification API is running", "docs": "/docs"}


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_price_range(
    specifications: MobileSpecifications,
    model: Literal["svm", "random_forest"] = Query(
        default="svm",
        description="Chọn mô hình dự đoán: 'svm' hoặc 'random_forest'",
    ),
) -> dict:
    try:
        classifier, scaler = load_artifacts(model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    feature_frame = build_feature_frame(specifications)
    if hasattr(scaler, "feature_names_in_"):
        feature_frame = feature_frame[list(scaler.feature_names_in_)]

    scaled_features = scaler.transform(feature_frame)
    if hasattr(classifier, "feature_names_in_"):
        scaled_features = pd.DataFrame(scaled_features, columns=classifier.feature_names_in_)

    prediction = int(classifier.predict(scaled_features)[0])
    segment, description = PRICE_DESCRIPTIONS[prediction]

    return {
        "model": MODEL_LABELS[model],
        "prediction": prediction,
        "segment": segment,
        "description": description,
    }