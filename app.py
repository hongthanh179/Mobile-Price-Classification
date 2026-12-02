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
    build_feature_frame,
    load_artifacts,
)

st.set_page_config(page_title="Phân loại giá điện thoại", layout="wide")
API_URL = os.getenv("MOBILE_PRICE_API_URL", "http://127.0.0.1:8000/predict")
PROJECT_ROOT = ROOT_DIR
MODEL_OPTIONS = {
    "Linear SVM — Nguyễn Hồng Thanh": "svm",
    "Random Forest — Nguyễn Hoàng Thái": "random_forest",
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
        "ram": 2688,
        "battery_power": 1500,
        "int_memory": 32,
        "n_cores": 6,
        "clock_speed": 2.0,
        "px_width": 1440,
        "px_height": 900,
        "sc_h": 15,
        "sc_w": 8,
        "pc": 13,
        "fc": 8,
        "mobile_wt": 140,
        "m_dep": 0.5,
        "talk_time": 14,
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
}

DEFAULT_VALUES = PRESET_SCENARIOS["Tùy chỉnh tự do (Mặc định)"]
for feature_key, default_val in DEFAULT_VALUES.items():
    if feature_key not in st.session_state:
        st.session_state[feature_key] = default_val


def load_selected_scenario() -> None:
    chosen = st.session_state["scenario_selector"]
    for feature_key, val in PRESET_SCENARIOS[chosen].items():
        st.session_state[feature_key] = val


st.title("Dự đoán phân khúc giá thiết bị di động")
st.write(
    "Ứng dụng hỗ trợ ước tính phân khúc giá của điện thoại dựa trên cấu hình phần cứng. "
    "Chọn một trong hai mô hình do các thành viên xây dựng để so sánh dự đoán."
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
                "Thành viên": "Nguyễn Hồng Thanh",
                "Mô hình": "Linear SVM",
                "Accuracy": f"{svm_metrics['accuracy']:.2%}",
                "Macro F1": f"{svm_metrics['macro avg']['f1-score']:.2%}",
            },
            {
                "Thành viên": "Nguyễn Hoàng Thái",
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


def predict_locally(payload: dict, model_name: str) -> dict:
    specifications = MobileSpecifications(**payload)
    classifier, scaler = load_artifacts(model_name)
    feature_frame = build_feature_frame(specifications)
    scaled_features = scaler.transform(feature_frame)

    if hasattr(classifier, "feature_names_in_"):
        scaled_features = pd.DataFrame(
            scaled_features,
            columns=classifier.feature_names_in_,
        )

    prediction = int(classifier.predict(scaled_features)[0])
    segment, description = PRICE_DESCRIPTIONS[prediction]
    return {
        "model": MODEL_LABELS[model_name],
        "segment": segment,
        "description": description,
    }


if st.button("Dự đoán phân khúc", type="primary", width="stretch"):
    payload = {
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

    model_name = MODEL_OPTIONS[selected_model_label]
    inference_mode = "FastAPI REST API"

    try:
        response = requests.post(
            API_URL,
            params={"model": model_name},
            json=payload,
            timeout=3,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException:
        inference_mode = "Mô hình tích hợp trực tiếp (Standalone)"
        try:
            result = predict_locally(payload, model_name)
        except FileNotFoundError as model_error:
            st.error(f"Không tìm thấy model để dự đoán: {model_error}")
            st.stop()

    st.markdown(f"### {result['model']} — {result['segment']}")
    st.write(result["description"])
    st.caption(f"Chế độ suy luận: {inference_mode}")