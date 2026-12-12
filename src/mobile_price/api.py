from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_COLUMNS = [
    "battery_power",
    "blue",
    "clock_speed",
    "dual_sim",
    "fc",
    "four_g",
    "int_memory",
    "m_dep",
    "mobile_wt",
    "n_cores",
    "pc",
    "px_height",
    "px_width",
    "ram",
    "sc_h",
    "sc_w",
    "talk_time",
    "three_g",
    "touch_screen",
    "wifi",
    "px_area",
    "sc_area",
]

MODEL_LABELS = {
    "svm": "Linear SVM",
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
    ram: int = Field(
        ...,
        ge=256,
        le=3998,
        description="Dung lượng RAM: từ 256 đến 3998 MB",
    )
    battery_power: int = Field(
        ...,
        ge=500,
        le=2000,
        description="Dung lượng pin: từ 500 đến 2000 mAh",
    )
    int_memory: int = Field(
        ...,
        ge=2,
        le=64,
        description="Bộ nhớ trong: từ 2 đến 64 GB",
    )
    n_cores: Literal[1, 2, 4, 6, 8] = Field(
        ...,
        description="Số nhân CPU: chỉ nhận 1, 2, 4, 6 hoặc 8 nhân",
    )
    clock_speed: float = Field(
        ...,
        ge=0.5,
        le=3.0,
        description="Xung nhịp CPU: từ 0.5 đến 3.0 GHz",
    )
    px_width: int = Field(
        ...,
        ge=500,
        le=2000,
        description="Độ phân giải màn hình ngang: từ 500 đến 2000 pixel",
    )
    px_height: int = Field(
        ...,
        ge=100,
        le=2000,
        description="Độ phân giải màn hình dọc: từ 100 đến 2000 pixel",
    )
    sc_h: int = Field(
        ...,
        ge=5,
        le=20,
        description="Chiều dài máy: từ 5 đến 20 cm",
    )
    sc_w: int = Field(
        ...,
        ge=1,
        le=18,
        description="Chiều rộng màn hình: từ 1 đến 18 cm",
    )
    pc: int = Field(
        ...,
        ge=0,
        le=20,
        description="Độ phân giải camera chính: từ 0 đến 20 MP",
    )
    fc: int = Field(
        ...,
        ge=0,
        le=20,
        description="Độ phân giải camera phụ: từ 0 đến 20 MP",
    )
    mobile_wt: int = Field(
        ...,
        ge=80,
        le=200,
        description="Khối lượng máy: từ 80 đến 200 g",
    )
    m_dep: float = Field(
        ...,
        ge=0.1,
        le=1.0,
        description="Độ dày thân máy: từ 0.1 đến 1.0 cm",
    )
    talk_time: int = Field(
        ...,
        ge=2,
        le=20,
        description="Thời gian đàm thoại liên tục: từ 2 đến 20 giờ",
    )
    dual_sim: Literal[0, 1] = Field(
        ...,
        description="Hỗ trợ 2 SIM: 0 (Không) hoặc 1 (Có)",
    )
    four_g: Literal[0, 1] = Field(
        ...,
        description="Hỗ trợ mạng 4G: 0 (Không) hoặc 1 (Có)",
    )
    three_g: Literal[0, 1] = Field(
        ...,
        description="Hỗ trợ mạng 3G: 0 (Không) hoặc 1 (Có)",
    )
    wifi: Literal[0, 1] = Field(
        ...,
        description="Hỗ trợ Wi-Fi: 0 (Không) hoặc 1 (Có)",
    )
    blue: Literal[0, 1] = Field(
        ...,
        description="Hỗ trợ Bluetooth: 0 (Không) hoặc 1 (Có)",
    )
    touch_screen: Literal[0, 1] = Field(
        ...,
        description="Màn hình cảm ứng: 0 (Không) hoặc 1 (Có)",
    )


PRESET_API_EXAMPLES = {
    "mac_dinh": {
        "summary": "Tùy chỉnh tự do (Mặc định)",
        "description": "RAM 2048 MB, Pin 1200 mAh, Bộ nhớ 32 GB, Màn hình 1200x800 px",
        "value": {
            "ram": 2048,
            "battery_power": 1200,
            "int_memory": 32,
            "n_cores": 6,
            "clock_speed": 1.8,
            "px_width": 1200,
            "px_height": 800,
            "sc_h": 14,
            "sc_w": 7,
            "pc": 10,
            "fc": 5,
            "mobile_wt": 140,
            "m_dep": 0.5,
            "talk_time": 10,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "muc_0": {
        "summary": "Mẫu Mức 0 — Phân khúc phổ thông",
        "description": "RAM 512 MB, Pin 800 mAh, Bộ nhớ 8 GB, Màn hình 720x480 px",
        "value": {
            "ram": 512,
            "battery_power": 800,
            "int_memory": 8,
            "n_cores": 2,
            "clock_speed": 1.0,
            "px_width": 720,
            "px_height": 480,
            "sc_h": 11,
            "sc_w": 5,
            "pc": 5,
            "fc": 2,
            "mobile_wt": 150,
            "m_dep": 0.7,
            "talk_time": 8,
            "dual_sim": 0,
            "four_g": 0,
            "three_g": 1,
            "wifi": 1,
            "blue": 0,
            "touch_screen": 1,
        },
    },
    "muc_1": {
        "summary": "Mẫu Mức 1 — Phân khúc tầm trung",
        "description": "RAM 1792 MB, Pin 1200 mAh, Bộ nhớ 16 GB, Màn hình 960x540 px",
        "value": {
            "ram": 1792,
            "battery_power": 1200,
            "int_memory": 16,
            "n_cores": 4,
            "clock_speed": 1.5,
            "px_width": 960,
            "px_height": 540,
            "sc_h": 12,
            "sc_w": 6,
            "pc": 8,
            "fc": 5,
            "mobile_wt": 145,
            "m_dep": 0.6,
            "talk_time": 10,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "muc_2": {
        "summary": "Mẫu Mức 2 — Phân khúc cận cao cấp",
        "description": "RAM 2560 MB, Pin 1250 mAh, Bộ nhớ 32 GB, Màn hình 1150x650 px",
        "value": {
            "ram": 2560,
            "battery_power": 1250,
            "int_memory": 32,
            "n_cores": 4,
            "clock_speed": 1.6,
            "px_width": 1150,
            "px_height": 650,
            "sc_h": 12,
            "sc_w": 6,
            "pc": 10,
            "fc": 4,
            "mobile_wt": 140,
            "m_dep": 0.5,
            "talk_time": 11,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "muc_3": {
        "summary": "Mẫu Mức 3 — Phân khúc cao cấp (Flagship)",
        "description": "RAM 3712 MB, Pin 1900 mAh, Bộ nhớ 64 GB, Màn hình 1920x1440 px",
        "value": {
            "ram": 3712,
            "battery_power": 1900,
            "int_memory": 64,
            "n_cores": 8,
            "clock_speed": 2.6,
            "px_width": 1920,
            "px_height": 1440,
            "sc_h": 16,
            "sc_w": 8,
            "pc": 20,
            "fc": 16,
            "mobile_wt": 135,
            "m_dep": 0.4,
            "talk_time": 18,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "ranh_gioi": {
        "summary": "Mẫu Ranh giới (Mức 1 → Mức 2: Test thông số phụ)",
        "description": "RAM 1920 MB, Pin 1200 mAh, Màn hình 550x150 px, Bộ nhớ 4 GB (nâng màn hình 1950x1900 & 64 GB sẽ lên Mức 2)",
        "value": {
            "ram": 1920,
            "battery_power": 1200,
            "int_memory": 4,
            "n_cores": 4,
            "clock_speed": 1.5,
            "px_width": 550,
            "px_height": 150,
            "sc_h": 8,
            "sc_w": 3,
            "pc": 5,
            "fc": 2,
            "mobile_wt": 150,
            "m_dep": 0.5,
            "talk_time": 8,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "case_a": {
        "summary": "So sánh 2 mô hình — Case A (SVM: Mức 1 | RF: Mức 2)",
        "description": "RAM 2432 MB, Pin 1200 mAh, Màn hình 550x150 px, Bộ nhớ 4 GB (SVM hạ Mức 1; RF giữ Mức 2)",
        "value": {
            "ram": 2432,
            "battery_power": 1200,
            "int_memory": 4,
            "n_cores": 4,
            "clock_speed": 1.5,
            "px_width": 550,
            "px_height": 150,
            "sc_h": 8,
            "sc_w": 3,
            "pc": 5,
            "fc": 2,
            "mobile_wt": 150,
            "m_dep": 0.5,
            "talk_time": 8,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
    "case_b": {
        "summary": "So sánh 2 mô hình — Case B (SVM: Mức 3 | RF: Mức 2)",
        "description": "RAM 2432 MB, Pin 1200 mAh, Màn hình 1950x1900 px, Bộ nhớ 64 GB (SVM đẩy Mức 3; RF vẫn giữ Mức 2)",
        "value": {
            "ram": 2432,
            "battery_power": 1200,
            "int_memory": 64,
            "n_cores": 4,
            "clock_speed": 1.5,
            "px_width": 1950,
            "px_height": 1900,
            "sc_h": 18,
            "sc_w": 15,
            "pc": 5,
            "fc": 2,
            "mobile_wt": 150,
            "m_dep": 0.5,
            "talk_time": 8,
            "dual_sim": 1,
            "four_g": 1,
            "three_g": 1,
            "wifi": 1,
            "blue": 1,
            "touch_screen": 1,
        },
    },
}


def build_feature_frame(
    specifications: MobileSpecifications,
    feature_order: list[str] | None = None,
) -> pd.DataFrame:
    data = specifications.model_dump()
    data["px_area"] = data["px_height"] * data["px_width"]
    data["sc_area"] = data["sc_h"] * data["sc_w"]
    ordered_cols = feature_order or FEATURE_COLUMNS
    return pd.DataFrame([data])[ordered_cols]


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


@app.post(
    "/predict",
    summary="Dự đoán phân khúc giá điện thoại",
    description=(
        "Nhận 20 thông số phần cứng của thiết bị di động (JSON) và trả về phân khúc giá (Mức 0 – Mức 3).\n\n"
        "**Phạm vi giá trị hợp lệ của 20 thuộc tính đầu vào:**\n"
        "- **Bộ xử lý & Bộ nhớ:** `ram` (256–3998 MB), `battery_power` (500–2000 mAh), `int_memory` (2–64 GB), `n_cores` (1, 2, 4, 6, 8 nhân), `clock_speed` (0.5–3.0 GHz)\n"
        "- **Màn hình & Camera:** `px_width` (500–2000 px), `px_height` (100–2000 px), `sc_h` (5–20 cm), `sc_w` (1–18 cm), `pc` (0–20 MP), `fc` (0–20 MP)\n"
        "- **Kích thước & Pin:** `mobile_wt` (80–200 g), `m_dep` (0.1–1.0 cm), `talk_time` (2–20 giờ)\n"
        "- **Kết nối & Cảm ứng (0 = Không, 1 = Có):** `dual_sim`, `four_g`, `three_g`, `wifi`, `blue`, `touch_screen`"
    ),
)
def predict_price_range(
    specifications: Annotated[
        MobileSpecifications,
        Body(openapi_examples=PRESET_API_EXAMPLES),
    ],
    model: Literal["svm", "random_forest"] = Query(
        default="svm",
        description="Chọn mô hình dự đoán: 'svm' (Linear SVM) hoặc 'random_forest' (Random Forest)",
    ),
) -> dict:
    try:
        classifier, scaler = load_artifacts(model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    feature_order = (
        list(scaler.feature_names_in_)
        if hasattr(scaler, "feature_names_in_")
        else FEATURE_COLUMNS
    )
    feature_frame = build_feature_frame(specifications, feature_order=feature_order)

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