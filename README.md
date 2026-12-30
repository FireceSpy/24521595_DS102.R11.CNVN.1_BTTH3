# BTTH3 - Hồi quy tuyến tính trên bộ dữ liệu thời tiết (Weather Linear Regression)

Dự án Học máy (Machine Learning) sử dụng dữ liệu thời tiết lịch sử quốc tế để thực hiện **4 bài tập** về mô hình **Hồi quy tuyến tính (Linear Regression)**: tự xây dựng mô hình bằng `NumPy`, chuẩn hóa dữ liệu, phân tích và xử lý đa cộng tuyến, và đối chiếu với thư viện `Scikit-learn`.

## 1. Giới thiệu chung

- **Nguồn dữ liệu:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- **API endpoint:** `https://archive-api.open-meteo.com/v1/archive`
- **Mô hình dữ liệu:** ERA5 reanalysis
- **Thời gian thu thập:** 01/01/2022 – 31/12/2025
- **Địa điểm:** 10 thành phố tại Việt Nam, Mỹ, Anh, Pháp, Đức, Nhật Bản, Hàn Quốc và Úc.
- **Dữ liệu gốc:** 14.610 dòng (10 thành phố × 1.461 ngày).
- **Dữ liệu sau tạo biến mục tiêu:** 14.600 dòng.
- **Biến mục tiêu (`y`):** `temperature_next_day` — nhiệt độ trung bình của ngày kế tiếp (°C).

Dữ liệu được thu thập bằng chương trình Python gửi HTTP request tới Open-Meteo API, nhận phản hồi JSON rồi chuyển sang CSV bằng Pandas (thu thập qua API, không phải scraping HTML).

> **Lưu ý về ý nghĩa dữ liệu:** ERA5 là dữ liệu tái phân tích khí tượng (reanalysis), không phải phép đo trực tiếp tại trạm thời tiết của từng thành phố. Bài toán này phục vụ mục đích thực nghiệm Học máy trên dữ liệu lịch sử, không phải hệ thống dự báo thời tiết theo thời gian thực.

## 2. Các thành phố được thu thập

| Thành phố | Quốc gia |
|---|---|
| Hanoi | Vietnam |
| Ho Chi Minh City | Vietnam |
| New York | United States |
| Los Angeles | United States |
| London | United Kingdom |
| Paris | France |
| Berlin | Germany |
| Tokyo | Japan |
| Seoul | South Korea |
| Sydney | Australia |

Mỗi địa điểm có 1.461 bản ghi ngày từ `2022-01-01` đến `2025-12-31`. Tọa độ do API trả về có thể khác nhẹ so với tọa độ gửi lên do dữ liệu ERA5 được cung cấp trên lưới địa lý.

## 3. Các biến thời tiết

| Tên cột trong dữ liệu | Ý nghĩa | Đơn vị |
|---|---|---|
| `temperature_2m_mean` | Nhiệt độ trung bình ngày | °C |
| `relative_humidity_2m_mean` | Độ ẩm tương đối trung bình | % |
| `precipitation_sum` | Tổng lượng mưa ngày | mm |
| `wind_speed_10m_max` | Tốc độ gió tối đa ở độ cao 10 m | km/h |
| `cloud_cover_mean` | Độ che phủ mây trung bình | % |
| `pressure_msl_mean` | Áp suất mực nước biển trung bình | hPa |
| `shortwave_radiation_sum` | Tổng bức xạ sóng ngắn | MJ/m² |

Các cột nhận diện và siêu dữ liệu (metadata) gồm `city`, `country`, tọa độ yêu cầu, tọa độ lưới thực tế, `timezone`, `elevation`, `weather_model` và `date`.

## 4. Cấu trúc thư mục

```text
Weather_Linear_Regression/
│
├── Data/
│   ├── Raw/
│   │   ├── *_raw_response.json
│   │   ├── *_weather_raw.csv
│   │   ├── weather_raw.csv
│   │   ├── collection_summary.csv
│   │   └── collection_errors.csv
│   │
│   └── Processed/
│       ├── weather_regression.csv
│       ├── feature_info.json
│       ├── X_train.csv
│       ├── X_val.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_val.csv
│       ├── y_test.csv
│       └── split_summary.csv
│
├── DataCollection/
│   ├── test_open_meteo.py
│   └── collect_weather.py
│
├── DataPreparation/
│   └── prepare_dataset.py
│
├── Notebooks/
│   └── Linear_Regression_Assignments.ipynb
│
├── Results/
│   ├── Assignment1/
│   ├── Assignment2/
│   ├── Assignment3/
│   └── Assignment4/
│
├── requirements.txt
└── README.md
```

## 5. Giới thiệu ngắn về 4 bài tập

Toàn bộ phần thực nghiệm và đánh giá được trình bày đồng bộ trong file [Notebooks/Linear_Regression_Assignments.ipynb](Notebooks/Linear_Regression_Assignments.ipynb):

| Bài tập | Tên nội dung | Điểm | Tóm tắt mục tiêu |
|---|---|---:|---|
| **Bài tập 1** | Hồi quy tuyến tính bằng NumPy | 3 | Tự xây dựng lớp `NumpyLinearRegression` (OLS có `intercept` dùng `np.linalg.lstsq`), huấn luyện, đánh giá bằng MSE, RMSE, MAE, R² và vẽ biểu đồ. |
| **Bài tập 2** | Chuẩn hóa dữ liệu | 3 | Chuẩn hóa Z-score (`mean = 0`, `variance = 1`) chỉ fit trên tập `Train` (giữ nguyên `y`), sau đó so sánh hiệu năng và hệ số mô hình trước/sau chuẩn hóa. |
| **Bài tập 3** | Kỹ thuật đặc trưng và đa cộng tuyến | 2 | Minh họa *Dummy Variable Trap* bằng cách khôi phục `city_Berlin`, phân tích Ma trận tương quan, VIF và hạng ma trận; loại bỏ biến dư thừa và đánh giá lại mô hình. |
| **Bài tập 4** | Hồi quy tuyến tính bằng Scikit-learn | 2 | Triển khai `LinearRegression` của `Scikit-learn`, so sánh với mô hình `NumPy` tự cài đặt trên dữ liệu gốc và dữ liệu sau xử lý ở Bài tập 3. |

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Cài đặt môi trường ảo

Khuyến nghị sử dụng **Python 3.10** trở lên. Mở PowerShell tại thư mục gốc `Weather_Linear_Regression` và chạy:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

Nếu PowerShell chặn việc kích hoạt môi trường ảo, chạy lệnh sau rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 6.2. Thu thập và tiền xử lý dữ liệu (nếu cần chạy lại từ đầu)

> Dự án đã có sẵn dữ liệu trong `Data/Raw/` và `Data/Processed/`, vì vậy bạn có thể bỏ qua bước này nếu chỉ muốn chạy notebook.

1. **Kiểm tra kết nối API với Hà Nội (tùy chọn):**

   ```powershell
   py DataCollection/test_open_meteo.py
   ```

2. **Thu thập dữ liệu của cả 10 thành phố:**

   ```powershell
   py DataCollection/collect_weather.py
   ```

   Kết quả gồm `weather_raw.csv`, `collection_summary.csv`, `collection_errors.csv` cùng file JSON/CSV riêng từng thành phố trong `Data/Raw/`.

3. **Tiền xử lý và chia tập dữ liệu hồi quy:**

   ```powershell
   py DataPreparation/prepare_dataset.py
   ```

   Chương trình kiểm tra chất lượng dữ liệu, tạo biến mục tiêu `temperature_next_day` theo từng thành phố, tạo hai đặc trưng chu kỳ `day_of_year_sin` / `day_of_year_cos`, mã hóa One-Hot (`drop_first=True`) và chia dữ liệu theo thời gian.

### 6.3. Cách chạy Notebook

**Cách 1: Mở bằng VS Code (khuyến nghị)**
1. Mở thư mục `Weather_Linear_Regression` trong VS Code.
2. Mở file `Notebooks/Linear_Regression_Assignments.ipynb`.
3. Chọn kernel Python thuộc môi trường ảo `.venv` ở góc trên bên phải.
4. Nhấn **Restart Kernel and Run All** để chạy toàn bộ notebook từ đầu đến cuối.

**Cách 2: Chạy bằng Jupyter trong terminal**

```powershell
.venv\Scripts\Activate.ps1
jupyter notebook Notebooks/Linear_Regression_Assignments.ipynb
```

Sau đó chọn kernel `.venv` và chạy **Kernel → Restart & Run All**.

**Cách 3: Thực thi tự động không giao diện (CLI)**

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace Notebooks/Linear_Regression_Assignments.ipynb
```

## 7. Phân chia dữ liệu

Dữ liệu được chia theo thứ tự thời gian dựa trên `target_date` (không chia ngẫu nhiên) để tránh rò rỉ dữ liệu tương lai:

| Tập dữ liệu | Khoảng ngày mục tiêu | Số mẫu |
|---|---|---:|
| Train | 02/01/2022 – 31/12/2024 | 10.950 |
| Validation | 01/01/2025 – 30/06/2025 | 1.810 |
| Test | 01/07/2025 – 31/12/2025 | 1.840 |
| **Tổng** | | **14.600** |

Sau tiền xử lý, `X` có **18 đặc trưng**: 7 biến thời tiết, 2 biến chu kỳ trong năm và 9 biến One-Hot đại diện cho 10 thành phố (`Berlin` là nhóm tham chiếu).

## 8. Tóm tắt kết quả các bài tập

### Bài tập 1 – Hồi quy tuyến tính bằng NumPy
- **Mô hình:** `NumpyLinearRegression` (OLS có `intercept`, giải bằng `np.linalg.lstsq()`).
- **Kết quả trên tập Test:** `MSE = 3.293471`, `RMSE = 1.814792 °C`, `MAE = 1.340756 °C`, `R² = 0.952465`.

### Bài tập 2 – Chuẩn hóa dữ liệu
- **Kết quả:** Chuẩn hóa chỉ tính `mean` và `std` trên tập `Train`. Giá trị trung bình sau chuẩn hóa xấp xỉ `0` và phương sai xấp xỉ `1`.
- **So sánh trên tập Test:** Cả hai mô hình đều đạt `MSE ≈ 3.293471`, `RMSE ≈ 1.814792 °C`, `MAE ≈ 1.340756 °C`, `R² ≈ 0.952465`. Chênh lệch dự đoán tuyệt đối lớn nhất trên tập Test khoảng $4.19 \times 10^{-13}$ °C (sai số dấu phẩy động).

### Bài tập 3 – Kỹ thuật đặc trưng và đa cộng tuyến
- **Trước xử lý:** Sau khi khôi phục `city_Berlin`, ma trận thiết kế có `20` cột (19 đặc trưng + `intercept`), `rank = 19` (`Full Rank = False`) và xuất hiện `VIF = inf`.
- **Sau xử lý:** Sau khi loại bỏ `city_Berlin`, ma trận còn `19` cột, `rank = 19` (`Full Rank = True`), toàn bộ chỉ số VIF còn lại đều nhỏ hơn ngưỡng `5.0`. Hiệu năng dự đoán gần như không thay đổi.

### Bài tập 4 – Hồi quy tuyến tính bằng Scikit-learn

| Mô hình (tập Test) | MSE | RMSE (°C) | MAE (°C) | R² |
|---|---:|---:|---:|---:|
| NumPy (Dữ liệu gốc) | 3.293471 | 1.814792 | 1.340756 | 0.952465 |
| Scikit-learn (Dữ liệu gốc) | 3.293471 | 1.814792 | 1.340756 | 0.952465 |
| Scikit-learn (Sau xử lý) | 3.293471 | 1.814792 | 1.340756 | 0.952465 |

Chênh lệch dự đoán tối đa giữa `NumPy` và `Scikit-learn` trên tập Test khoảng $4.76 \times 10^{-13}$ °C; hai mô hình `Scikit-learn` trên dữ liệu gốc và sau xử lý cho kết quả trùng khớp hoàn toàn (`0.0`).

## 9. Thư mục kết quả (`Results/`)

- **`Results/Assignment1/`:** Chỉ số đánh giá, hệ số mô hình, dự đoán tập Test, biểu đồ thực tế vs dự đoán và biểu đồ phần dư.
- **`Results/Assignment2/`:** Tham số chuẩn hóa, các tập dữ liệu đã chuẩn hóa, bảng so sánh chỉ số, chênh lệch dự đoán, bảng so sánh hệ số và biểu đồ.
- **`Results/Assignment3/`:** Ma trận tương quan và heatmap, VIF trước/sau, danh sách đặc trưng giữ lại/bị loại, hạng ma trận và biểu đồ so sánh.
- **`Results/Assignment4/`:** Bảng so sánh 3 mô hình, chênh lệch dự đoán, so sánh hệ số và `intercept`, thời gian huấn luyện và các biểu đồ đánh giá.

## 10. Nguồn dữ liệu và ghi công

Dữ liệu được lấy từ [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (mô hình ERA5) theo giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Weather data: Open-Meteo Historical Weather API, ERA5 reanalysis (10 cities, 2022-01-01 to 2025-12-31). Raw JSON responses were converted to CSV, and next-day temperature targets and calendar features were derived for this project. License: CC BY 4.0. Source: https://open-meteo.com/.

## 11. Hạn chế

- Dữ liệu ERA5 là dữ liệu tái phân tích trên lưới địa lý, không phải số đo trực tiếp tại trạm quan trắc.
- Mô hình chỉ được đánh giá trên giai đoạn tương lai của 10 thành phố đã có trong tập huấn luyện, chưa đánh giá khả năng tổng quát hóa sang thành phố mới.
- Hồi quy tuyến tính chỉ mô tả mối quan hệ tuyến tính trong khi các hiện tượng khí tượng thực tế có thể phi tuyến và phức tạp hơn.
