import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mobile_price.api import (
    MODEL_LABELS,
    MobileSpecifications,
    PRICE_DESCRIPTIONS,
    load_artifacts,
)

DEFAULT_FEATURE_COLUMNS = [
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

st.set_page_config(page_title="Phân loại giá điện thoại", layout="wide")
API_URL = os.getenv("MOBILE_PRICE_API_URL", "http://127.0.0.1:8000/predict")
PROJECT_ROOT = ROOT_DIR
MODEL_OPTIONS = {
    "Linear SVM": "svm",
    "Random Forest": "random_forest",
}

PRESET_SCENARIOS = {
    "Tùy chỉnh tự do (Mặc định)": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "Mẫu Mức 0 — Phân khúc phổ thông": {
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
        "dual_sim": False,
        "four_g": False,
        "three_g": True,
        "wifi": True,
        "blue": False,
        "touch_screen": True,
    },
    "Mẫu Mức 1 — Phân khúc tầm trung": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "Mẫu Mức 2 — Phân khúc cận cao cấp": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "Mẫu Mức 3 — Phân khúc cao cấp (Flagship)": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "Mẫu Ranh giới (Mức 1 → Mức 2: Test thông số phụ)": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "So sánh 2 mô hình — Case A (SVM: Mức 1 | RF: Mức 2)": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
    "So sánh 2 mô hình — Case B (SVM: Mức 3 | RF: Mức 2)": {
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
        "dual_sim": True,
        "four_g": True,
        "three_g": True,
        "wifi": True,
        "blue": True,
        "touch_screen": True,
    },
}

DEFAULT_VALUES = PRESET_SCENARIOS["Tùy chỉnh tự do (Mặc định)"]
for feature_key, default_val in DEFAULT_VALUES.items():
    if feature_key not in st.session_state:
        st.session_state[feature_key] = default_val


def load_selected_scenario() -> None:
    chosen = st.session_state["scenario_selector"]
    for k, val in PRESET_SCENARIOS[chosen].items():
        st.session_state[k] = val


@st.cache_resource
def get_cached_artifacts(chosen_model: str):
    return load_artifacts(chosen_model)


st.title("Dự đoán phân khúc giá thiết bị di động")
st.write(
    "Ứng dụng hỗ trợ ước tính phân khúc giá của điện thoại dựa trên cấu hình phần cứng. "
    "Chọn một trong hai mô hình đã xây dựng để so sánh dự đoán."
)

selected_model_label = st.selectbox("Mô hình dự đoán", list(MODEL_OPTIONS))
st.caption(f"Mô hình đang chọn: {selected_model_label}")

try:
    with open(PROJECT_ROOT / "reports" / "metrics.json", encoding="utf-8") as file:
        svm_metrics = json.load(file)
    with open(PROJECT_ROOT / "reports" / "metrics_rf.json", encoding="utf-8") as file:
        rf_metrics = json.load(file)
except (OSError, json.JSONDecodeError) as error:
    st.error(f"Không đọc được metrics để so sánh mô hình: {error}")
else:
    st.subheader("So sánh kết quả trên tập kiểm thử")
    st.dataframe(
        [
            {
                "Mô hình": "Linear SVM",
                "Accuracy": f"{svm_metrics['accuracy']:.2%}",
                "Macro F1": f"{svm_metrics['macro avg']['f1-score']:.2%}",
            },
            {
                "Mô hình": "Random Forest",
                "Accuracy": f"{rf_metrics['test']['accuracy']:.2%}",
                "Macro F1": f"{rf_metrics['test']['f1_macro']:.2%}",
            },
        ],
        width="stretch",
    )

st.write("---")

selected_scenario = st.selectbox(
    "Chọn kịch bản cấu hình mẫu (Demo nhanh)",
    list(PRESET_SCENARIOS.keys()),
    key="scenario_selector",
    on_change=load_selected_scenario,
)

if selected_scenario == "Mẫu Ranh giới (Mức 1 → Mức 2: Test thông số phụ)":
    st.info(
        "Cấu hình đang nằm sát ranh giới Mức 1 (RAM = 1920 MB, Pin = 1200 mAh). "
        "Hãy bấm Dự đoán để xem Mức 1, sau đó giữ nguyên RAM và Pin, kéo tăng Độ phân giải màn hình ngang (1950 px), "
        "dọc (1900 px) và Bộ nhớ trong (64 GB) rồi bấm Dự đoán lại để thấy phân khúc nhảy lên Mức 2."
    )
elif selected_scenario == "So sánh 2 mô hình — Case A (SVM: Mức 1 | RF: Mức 2)":
    st.info(
        "Case A (RAM = 2432 MB nhưng màn hình 550×150 px và bộ nhớ 4 GB rất thấp): "
        "Linear SVM cộng dồn điểm tất cả thông số nên hạ xuống Mức 1, trong khi Random Forest chia ngưỡng cứng theo RAM nên giữ Mức 2."
    )
elif selected_scenario == "So sánh 2 mô hình — Case B (SVM: Mức 3 | RF: Mức 2)":
    st.info(
        "Case B (Giữ nguyên RAM = 2432 MB nhưng nâng màn hình lên 1950×1900 px và bộ nhớ 64 GB): "
        "Linear SVM cộng hưởng trọng số nên đẩy lên Mức 3, trong khi Random Forest vẫn đóng khung ở Mức 2."
    )

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Bộ xử lý và bộ nhớ")
    ram = st.slider("Dung lượng RAM (MB)", 256, 4000, step=128, key="ram")
    battery_power = st.slider("Dung lượng pin (mAh)", 500, 2000, step=50, key="battery_power")
    int_memory = st.slider("Bộ nhớ trong (GB)", 2, 64, key="int_memory")
    n_cores = st.selectbox("Số nhân CPU", [1, 2, 4, 6, 8], key="n_cores")
    clock_speed = st.slider("Xung nhịp CPU (GHz)", 0.5, 3.0, step=0.1, key="clock_speed")

with col2:
    st.subheader("Màn hình và camera")
    px_width = st.slider("Độ phân giải màn hình ngang (pixel)", 500, 2000, key="px_width")
    px_height = st.slider("Độ phân giải màn hình dọc (pixel)", 100, 2000, key="px_height")
    sc_h = st.slider("Chiều dài máy (cm)", 5, 20, key="sc_h")
    sc_w = st.slider("Chiều rộng màn hình (cm)", 1, 18, key="sc_w")
    pc = st.slider("Độ phân giải camera chính (MP)", 0, 20, key="pc")
    fc = st.slider("Độ phân giải camera phụ (MP)", 0, 20, key="fc")

with col3:
    st.subheader("Kích thước và kết nối")
    mobile_wt = st.slider("Khối lượng máy (g)", 80, 200, key="mobile_wt")
    m_dep = st.slider("Độ dày thân máy (cm)", 0.1, 1.0, step=0.1, key="m_dep")
    talk_time = st.slider("Thời gian đàm thoại liên tục (giờ)", 2, 20, key="talk_time")

    st.write("Khả năng kết nối:")
    dual_sim = 1 if st.checkbox("Hỗ trợ 2 SIM", key="dual_sim") else 0
    four_g = 1 if st.checkbox("Hỗ trợ mạng 4G", key="four_g") else 0
    three_g = 1 if st.checkbox("Hỗ trợ mạng 3G", key="three_g") else 0
    wifi = 1 if st.checkbox("Hỗ trợ Wi-Fi", key="wifi") else 0
    blue = 1 if st.checkbox("Hỗ trợ Bluetooth", key="blue") else 0
    touch_screen = 1 if st.checkbox("Màn hình cảm ứng", key="touch_screen") else 0

st.write("---")


def predict_locally(spec_payload: dict, chosen_model: str) -> dict:
    specifications = MobileSpecifications(**spec_payload)
    classifier, scaler = get_cached_artifacts(chosen_model)

    data = specifications.model_dump()
    data["px_area"] = data["px_height"] * data["px_width"]
    data["sc_area"] = data["sc_h"] * data["sc_w"]

    feature_order = (
        list(scaler.feature_names_in_)
        if hasattr(scaler, "feature_names_in_")
        else DEFAULT_FEATURE_COLUMNS
    )
    feature_frame = pd.DataFrame([data])[feature_order]
    scaled_features = scaler.transform(feature_frame)

    if hasattr(classifier, "feature_names_in_"):
        scaled_features = pd.DataFrame(
            scaled_features,
            columns=classifier.feature_names_in_,
        )

    prediction = int(classifier.predict(scaled_features)[0])
    segment, description = PRICE_DESCRIPTIONS[prediction]
    return {
        "model": MODEL_LABELS[chosen_model],
        "segment": segment,
        "description": description,
    }


if st.button("Dự đoán phân khúc", type="primary", width="stretch"):
    request_payload = {
        "battery_power": battery_power,
        "blue": blue,
        "clock_speed": clock_speed,
        "dual_sim": dual_sim,
        "fc": fc,
        "four_g": four_g,
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": three_g,
        "touch_screen": touch_screen,
        "wifi": wifi,
    }

    target_model = MODEL_OPTIONS[selected_model_label]
    inference_mode = "FastAPI REST API"

    try:
        response = requests.post(
            API_URL,
            params={"model": target_model},
            json=request_payload,
            timeout=0.5,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException:
        inference_mode = "Mô hình tích hợp trực tiếp (Standalone)"
        try:
            result = predict_locally(request_payload, target_model)
        except FileNotFoundError as model_error:
            st.error(f"Không tìm thấy model để dự đoán: {model_error}")
            st.stop()

    st.markdown(f"### {result['model']} — {result['segment']}")
    st.write(result["description"])
    st.caption(f"Chế độ suy luận: {inference_mode}")