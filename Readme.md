# Nghiên cứu và ứng dụng học máy trong dự báo chỉ số chất lượng không khí cho 34 tỉnh thành Việt Nam

Bộ dữ liệu VN_AQI theo giờ cho 34 tỉnh/thành, thực nghiệm các mô hình dự báo AQI 24 giờ tới và dashboard triển khai mô hình Ensemble Ridge + XGBoost.

## 1. Cấu trúc

```
KLTN_SourceCode_LuongGiaHan/
├── Readme.md
└── Source/
    ├── 1_du_lieu/                       # chạy trên Google Colab
    │   ├── Thu_thap_du_lieu.ipynb       # thu thập dữ liệu ô nhiễm OpenWeather (lịch sử 730 ngày + giờ hiện tại) cho 34 điểm
    │   └── Xay_dung_bo_du_lieu.ipynb    # kiểm tra tính nhất quán, lọc từ 04/2025, NowCast, VN_AQI giờ,
    │                                    #   lấy khí tượng NASA POWER theo giờ, ghép và điền khuyết
    ├── 2_thuc_nghiem/                   # chạy trên Google Colab
    │   ├── NB0_EDA.ipynb                # phân tích khám phá dữ liệu
    │   ├── NB1_KB1_KB4.ipynb            # kịch bản KB1 – KB4 (persistence + 5 mô hình)
    │   ├── NB2_KB5_KB6.ipynb            # tinh chỉnh, mô hình toàn quốc, Ensemble; KB5 và KB6 (mùa đông)
    │   ├── NB3_Export_Models.ipynb      # huấn luyện mô hình cuối, xuất file mô hình, đo hiệu năng
    │   ├── NB4_Evaluation_Report.ipynb  # kiểm định, đánh giá mô hình triển khai, hình/bảng của báo cáo
    │   └── NB5_Online_Evaluation.ipynb  # sai số dự báo trong vận hành, đọc nhật ký của dashboard
    └── 3_dashboard/                     # ứng dụng web Dash
        ├── common.py                    # mô-đun dùng chung: nạp dữ liệu, tạo đặc trưng, chia dữ liệu, huấn luyện, độ đo
        ├── forecaster.py                # huấn luyện/xuất mô hình cuối; hàm dự báo dùng chung với dashboard
        ├── aqi_utils.py                 # NowCast và VN_AQI theo QĐ 1459
        ├── app.py                       # giao diện và callback
        ├── data_service.py              # thread nền gọi API, tính AQI, cache, dự báo trước cho mọi tỉnh
        ├── openweather_client.py        # dữ liệu ô nhiễm (OpenWeather)
        ├── weather_forecast_client.py   # thời tiết Open-Meteo, quy đổi về thang đo NASA POWER
        ├── forecast_service.py          # nạp mô hình một lần, cache kết quả dự báo
        ├── forecast_log.py              # ghi nhật ký dự báo và AQI thực tế
        ├── locations.py                 # 34 tỉnh/thành và tọa độ
        ├── assets/style.css
        ├── logs/                        # nhật ký vận hành (đầu vào của NB5)
        └── requirements.txt
```

`common.py`, `forecaster.py` và `aqi_utils.py` chỉ có một bản, đặt trong `Source/3_dashboard/`; các notebook ở `Source/2_thuc_nghiem/` dùng chính ba file này.

## 2. Dữ liệu và mô hình

Thư mục AQI_KB trên Google Drive: https://drive.google.com/drive/folders/1wSNoWfS7DNBCayYn2rCsPjEuxoxNG0Ee

- `final_vn_aqi_hourly_dataset.csv`: bộ dữ liệu theo giờ, 04/2025 – 08/2026 (https://drive.google.com/file/d/1eFlOX2Cualb5y5Dc2vFmIO24w_3EkFi-/view)
- `openweather_air_pollution.csv`: dữ liệu ô nhiễm thô
- `models_final/aqi_forecast_models.pkl.gz`: mô hình triển khai (277 MB)

## 3. Chạy notebook (Google Colab)

1. Chép vào thư mục `AQI_KB` trên Google Drive: các notebook, ba file `common.py`, `forecaster.py`, `aqi_utils.py`, hai file dữ liệu và thư mục `logs/` (cho NB5).
2. Chạy theo thứ tự: Thu_thap_du_lieu → Xay_dung_bo_du_lieu → NB0 → NB1 → NB2 → NB3 → NB4. NB5 chạy độc lập.
3. NB1, NB2 cần runtime GPU. Notebook thu thập yêu cầu nhập khóa OpenWeather.

## 4. Chạy dashboard

Yêu cầu Python 3.10 trở lên. Tải file mô hình và đặt vào `Source/3_dashboard/models/`, sau đó:

```powershell
cd Source/3_dashboard
pip install -r requirements.txt
$env:OPENWEATHER_API_KEY = "<khoa-api>"
python app.py
```

Mở <http://127.0.0.1:8050>. Không có khóa API thì dashboard chạy bằng dữ liệu giả lập.
