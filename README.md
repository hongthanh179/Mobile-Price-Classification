<a id="top"></a>

# Dự đoán Phân khúc Giá Thiết bị Di động (Mobile Price Classification)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Linear%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-96.25%25-brightgreen)

Hệ thống Học máy phân loại phân khúc giá điện thoại di động thành 4 nhóm từ phổ thông đến cao cấp dựa trên các thông số cấu hình phần cứng. Dự án được tổ chức theo quy trình **CRISP-DM** kết hợp kiến trúc pipeline module hóa, cung cấp dịch vụ suy luận **FastAPI** và giao diện tương tác trực tiếp bằng **Streamlit**.

---

## Mục lục

- [1. Giới thiệu đề tài](#1-giới-thiệu-đề-tài)
- [2. Cấu trúc thư mục dự án](#2-cấu-trúc-thư-mục-dự-án)
- [3. Quy trình xử lý và mô hình hóa](#3-quy-trình-xử-lý-và-mô-hình-hóa)
- [4. Kết quả thực nghiệm](#4-kết-quả-thực-nghiệm)
- [5. Hướng dẫn cài đặt và chạy ứng dụng](#5-hướng-dẫn-cài-đặt-và-chạy-ứng-dụng)
- [6. Triển khai ứng dụng web](#6-triển-khai-ứng-dụng-web)
- [7. Thông tin đồ án](#7-thông-tin-đồ-án)

---

## 1. Giới thiệu đề tài

Trong thị trường thiết bị di động cạnh tranh cao, việc định vị phân khúc giá dựa trên thông số kỹ thuật phần cứng giúp nhà sản xuất và đơn vị bán lẻ tối ưu hóa chiến lược sản phẩm. Bài toán sử dụng tập dữ liệu gồm **2.000 mẫu thiết bị** với **20 thuộc tính phần cứng** đầu vào (RAM, dung lượng pin, bộ nhớ trong, độ phân giải màn hình, camera, kết nối...) để phân loại vào 4 nhãn mục tiêu (`price_range`):

* **Mức 0 (`Low`):** Phân khúc phổ thông.
* **Mức 1 (`Medium`):** Phân khúc tầm trung.
* **Mức 2 (`High`):** Phân khúc cận cao cấp.
* **Mức 3 (`Very High`):** Phân khúc cao cấp (Flagship).

[↑ Quay lại đầu trang](#top)

---

## 2. Cấu trúc thư mục dự án

```text
Mobile-Price-Classification/
├── config/
│   └── params.yaml                         # Tham số cấu hình pipeline và siêu tham số mô hình
├── data/
│   ├── external/                           # Dữ liệu bổ sung bên ngoài (nếu có)
│   ├── processed/                          # Dữ liệu sạch sau tiền xử lý (train_cleaned.csv)
│   └── raw/                                # Dữ liệu thô ban đầu từ Kaggle (train.csv)
├── models/
│   ├── best_svm_model.joblib               # Mô hình Linear SVM tối ưu (C = 1.0)
│   ├── rf_model.joblib                     # Mô hình Random Forest đối chứng
│   └── scaler.joblib                       # Bộ chuẩn hóa dữ liệu StandardScaler
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb  # Phân tích khám phá dữ liệu (EDA) & tiền xử lý
│   ├── 02_model_experiments.ipynb          # Thực nghiệm, tinh chỉnh và đánh giá Linear SVM
│   └── 03_random_forest_experiments.ipynb  # Thực nghiệm chuyên sâu Decision Tree & Random Forest
├── reports/
│   ├── figures/                            # Biểu đồ phân tích, ma trận nhầm lẫn và sơ đồ luồng
│   ├── metrics.json                        # Báo cáo chỉ số đánh giá chi tiết Linear SVM (JSON)
│   └── metrics_rf.json                     # Báo cáo chỉ số đánh giá chi tiết Random Forest (JSON)
├── src/
│   └── mobile_price/
│       ├── __init__.py                     # Khởi tạo package mobile_price
│       ├── api.py                          # Dịch vụ RESTful API suy luận (FastAPI)
│       ├── data_preprocessing.py           # Làm sạch dữ liệu và tạo đặc trưng phái sinh
│       ├── model_evaluation.py             # Đánh giá trên tập kiểm thử và xuất biểu đồ
│       ├── model_training.py               # Huấn luyện Linear SVM và lưu artifacts
│       ├── rf_training.py                  # Huấn luyện, tinh chỉnh và đối chiếu Random Forest
│       └── utils.py                        # Các hàm tiện ích quản lý đường dẫn và đọc/ghi file
├── test/
│   └── test_api.py                         # Kiểm thử đơn vị (Unit Tests) cho lược đồ và API suy luận
├── .gitignore                              # Cấu hình loại trừ file tạm khỏi Git
├── app.py                                  # Ứng dụng web dự đoán tương tác (Streamlit)
├── draw_pipeline.py                        # Script vẽ sơ đồ luồng xử lý hệ thống
├── main.py                                 # Điểm khởi chạy toàn bộ pipeline huấn luyện chính
├── README.md                               # Tài liệu hướng dẫn dự án
├── requirements.txt                        # Danh sách thư viện phụ thuộc
└── setup.py                                # Cấu hình đóng gói package
```

[↑ Quay lại đầu trang](#top)

---

## 3. Quy trình xử lý và mô hình hóa

1. **Làm sạch dữ liệu (`data_preprocessing.py`):**
   * Xử lý các giá trị `0` bất hợp lý về mặt vật lý ở hai thuộc tính chiều rộng màn hình (`sc_w` — 180 mẫu) và chiều cao điểm ảnh (`px_height` — 2 mẫu) bằng giá trị trung vị (`median`) của các mẫu hợp lệ (`> 0`).
2. **Kỹ nghệ đặc trưng (Feature Engineering):**
   * Tạo thêm 2 đặc trưng tương tác phản ánh không gian hiển thị thực tế:
     * `px_area = px_height * px_width` (Tổng số điểm ảnh màn hình)
     * `sc_area = sc_h * sc_w` (Diện tích bề mặt màn hình vật lý)
   * Nâng tổng số đặc trưng đầu vào từ 20 lên **22 thuộc tính**.
3. **Phân chia dữ liệu và Chuẩn hóa:**
   * Chia tập dữ liệu theo tỷ lệ **80% huấn luyện (1.600 mẫu) / 20% kiểm thử (400 mẫu)** có phân tầng (`stratify=y`, `random_state=42`).
   * Áp dụng `StandardScaler` (chỉ `fit` trên tập huấn luyện và `transform` trên tập kiểm thử) để ngăn ngừa rò rỉ dữ liệu (Data Leakage).
4. **Huấn luyện & Đối chiếu mô hình (`model_training.py`, `rf_training.py`):**
   * **Mô hình chính:** Support Vector Machine với nhân tuyến tính (`SVC(kernel='linear', C=1.0, random_state=42)`), ưu tiên biên phân tách rộng và khả năng tổng quát hóa ổn định.
   * **Mô hình đối chứng:** Random Forest tối ưu qua `GridSearchCV` (`n_estimators=100`, `max_features=0.7`, `min_samples_leaf=2`, `random_state=42`).

[↑ Quay lại đầu trang](#top)

---

## 4. Kết quả thực nghiệm

Đánh giá mô hình chính **Linear SVM (`C = 1.0`)** trên tập kiểm thử độc lập gồm **400 mẫu** (100 mẫu mỗi phân khúc):

| Phân khúc giá (`price_range`) | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 (Phổ thông - Low)** | 0.98 | 0.98 | 0.98 | 100 |
| **1 (Tầm trung - Medium)** | 0.96 | 0.94 | 0.95 | 100 |
| **2 (Cận cao cấp - High)** | 0.95 | 0.94 | 0.94 | 100 |
| **3 (Cao cấp - Very High)** | 0.96 | 0.99 | 0.98 | 100 |
| **Accuracy (Độ chính xác tổng thể)** | — | — | **96.25%** | **400** |
| **Macro Avg (Trung bình cộng)** | **0.96** | **0.96** | **0.96** | **400** |
| **Weighted Avg (Trung bình trọng số)** | **0.96** | **0.96** | **0.96** | **400** |

**Đối chiếu tổng hợp hai mô hình trên tập kiểm thử:**
* **Linear SVM (`C = 1.0`):** Accuracy **96.25%** (385/400 mẫu đúng), Macro F1 **96.24%** (toàn bộ 15 mẫu sai chỉ nằm ở các phân khúc liền kề).
* **Random Forest tối ưu:** Accuracy **91.50%** (366/400 mẫu đúng), Macro F1 **91.50%**.

[↑ Quay lại đầu trang](#top)

---

## 5. Hướng dẫn cài đặt và chạy ứng dụng

### Bước 1: Clone repository về máy
```bash
git clone [https://github.com/hongthanh179/Mobile-Price-Classification.git](https://github.com/hongthanh179/Mobile-Price-Classification.git)
cd Mobile-Price-Classification
```

### Bước 2: Tạo môi trường ảo và cài đặt thư viện
```bash
python -m venv .venv
# Kích hoạt trên Windows:
.venv\Scripts\activate
# Kích hoạt trên macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Bước 3: Chạy lại pipeline huấn luyện và đánh giá (tùy chọn)
*(Bỏ qua bước này nếu sử dụng trực tiếp các artifact đã đóng gói sẵn trong thư mục `models/`)*
```bash
# Huấn luyện và đánh giá mô hình chính Linear SVM (C = 1.0):
python main.py

# Huấn luyện và đánh giá mô hình đối chứng Random Forest:
python -m src.mobile_price.rf_training
```
*(Lưu ý: `.gitignore` loại trừ dữ liệu thô trong `data/raw/`. Nếu chạy lại pipeline từ đầu, vui lòng tải bộ dữ liệu từ Kaggle và đặt vào `data/raw/train.csv`).*

### Bước 4: Khởi chạy API và giao diện Streamlit
Mở hai terminal tại thư mục gốc dự án. Terminal thứ nhất chạy dịch vụ FastAPI:
```bash
uvicorn src.mobile_price.api:app --reload
```

Terminal thứ hai chạy giao diện web Streamlit:
```bash
streamlit run app.py
```
* Giao diện ứng dụng mở tại: `http://localhost:8501`
* Tài liệu tương tác Swagger UI của API tại: `http://127.0.0.1:8000/docs`
* Trên giao diện, chọn **Linear SVM** hoặc **Random Forest** cùng các kịch bản cấu hình mẫu để kiểm thử và so sánh dự đoán trực tiếp.

### Bước 5: Chạy kiểm thử đơn vị (Unit Tests)
```bash
python -m unittest discover -s test -v
```

[↑ Quay lại đầu trang](#top)

---

## 6. Triển khai ứng dụng web

Ứng dụng Streamlit kết nối với FastAPI thông qua biến môi trường `MOBILE_PRICE_API_URL` (mặc định `http://127.0.0.1:8000/predict`). Khi triển khai trực tiếp lên **Streamlit Community Cloud** mà không chạy kèm dịch vụ API độc lập, giao diện tự động kích hoạt chế độ dự phòng **Standalone** (nạp trực tiếp trọng số từ `models/` kèm bộ nhớ đệm `@st.cache_resource`), đảm bảo hệ thống vận hành ổn định và phản hồi tức thì.

[↑ Quay lại đầu trang](#top)

---

## 7. Thông tin đồ án

* **Đề tài:** Dự đoán phân khúc giá thiết bị di động (Mobile Price Classification)
* **Học phần:** Máy học — Khoa Công nghệ Thông tin, Trường Đại học Sài Gòn (SGU)
* **Giảng viên hướng dẫn:** TS. Nguyễn Thanh Phước
* **Sinh viên thực hiện:**
  * Nguyễn Hoàng Thái — `3124560079`
  * Nguyễn Hồng Thanh — `3124720065`
* **Công nghệ sử dụng:** Python, Scikit-learn, FastAPI, Pydantic, Streamlit, Pandas, NumPy, Matplotlib, Seaborn

[↑ Quay lại đầu trang](#top)