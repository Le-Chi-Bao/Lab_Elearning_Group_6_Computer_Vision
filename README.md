# Computer Vision — Lab Exercises

Kho lưu trữ các bài thực hành môn **Thị giác máy tính (Computer Vision)** của nhóm 6. Repo gồm notebook, mã nguồn Python, dữ liệu mẫu, kết quả minh họa và tài liệu cho các lab từ 1 đến 5.

## Nội dung

| Lab | Chủ đề | Thành phần chính |
|---|---|---|
| [Lab 1](lab1/) | Xử lý ảnh cơ bản | Đọc ảnh, ảnh xám, resize, cắt ảnh và vẽ chữ |
| [Lab 2](lab2/) | Tăng cường và lọc ảnh | Độ sáng, tương phản, âm bản, nhị phân hóa, lọc trung bình/Gaussian/Median/Bilateral, Sobel và Prewitt |
| [Lab 3](Lab_3/) | Phát hiện biên Canny | Canny thủ công, OpenCV, scikit-image, benchmark, phát hiện vùng/hình dạng và xử lý video |
| [Lab 4](Lab_4/) | So sánh ảnh bằng Wavelet Hash | Trích xuất Wavelet, mã hash 64-bit, khoảng cách Hamming, đánh giá ROC và tìm kiếm ảnh tương tự |
| [Lab 5](Lab_5/) | Feature Detection và Image Matching | Notebook Facenet, dữ liệu ảnh khuôn mặt và tài liệu chương 3 |

## Cấu trúc thư mục

```text
.
├── lab1/                  # Bài thực hành chương 1
├── lab2/                  # Xử lý ảnh cơ bản với OpenCV
├── Lab_3/                 # Canny Edge Detector
│   ├── canny_lab.py
│   ├── Canny_Flow.ipynb
│   ├── images/
│   └── outputs/
├── Lab_4/                 # Wavelet Hash
│   ├── wavelet_lab.py
│   ├── Wavelet_Flow.ipynb
│   ├── data/
│   ├── src/
│   └── tests/
├── Lab_5/                 # Feature detection / image matching
├── input.jpg              # Ảnh mẫu ở thư mục gốc
└── README.md
```

## Yêu cầu môi trường

- Python 3.10 trở lên được khuyến nghị.
- Jupyter Notebook hoặc VS Code có extension Python/Jupyter nếu chạy notebook.
- Các thư viện cụ thể được liệt kê trong `requirements.txt` của từng lab.

## Cài đặt

Nên tạo môi trường ảo riêng cho mỗi lab để tránh xung đột phiên bản:

```powershell
cd lab2
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Thay `lab2` bằng `Lab_3` hoặc `Lab_4` khi làm lab tương ứng. Trên Linux/macOS, thay đường dẫn Python bằng `./.venv/bin/python`.

## Chạy nhanh

### Lab 1 và Lab 2

Mở các file `.ipynb` bằng Jupyter/VS Code và chạy từng cell. Lab 2 có hướng dẫn chi tiết hơn trong [lab2/README.md](lab2/README.md).

### Lab 3

```powershell
cd Lab_3
python -m pip install -r requirements.txt
python canny_lab.py
python -m unittest -v
```

Notebook chính là [Canny_Flow.ipynb](Lab_3/Canny_Flow.ipynb). Kết quả sinh ra được lưu trong `Lab_3/outputs/`.

### Lab 4

```powershell
cd Lab_4
python -m pip install -r requirements.txt
python wavelet_lab.py prepare-demo
python wavelet_lab.py evaluate
python -m unittest discover -s tests -v
```

Notebook chính là [Wavelet_Flow.ipynb](Lab_4/Wavelet_Flow.ipynb). Xem [Lab_4/README.md](Lab_4/README.md) để biết cách tạo dữ liệu, đánh giá và tìm kiếm ảnh tương tự.

### Lab 5

Mở [Lab5_Facenet_code.ipynb](Lab_5/src/Lab5_Facenet_code.ipynb) bằng Jupyter hoặc VS Code. Tài liệu tham khảo nằm trong thư mục `Lab_5/Task/` và các file PDF của chương 3.

## Quy ước làm việc

1. Chạy lệnh tại đúng thư mục của lab.
2. Kiểm tra đường dẫn ảnh đầu vào nếu notebook báo không tìm thấy file.
3. Không ghi đè dữ liệu gốc; lưu kết quả vào thư mục `outputs/` hoặc thư mục kết quả tương ứng.
4. Ghi rõ phiên bản Python, thư viện, tham số và nguồn dữ liệu khi đưa kết quả vào báo cáo.

## Ghi chú

Một số notebook có thể cần tải package hoặc chọn lại kernel Python sau khi tạo môi trường ảo. Kết quả benchmark phụ thuộc vào phần cứng, phiên bản thư viện và cấu hình chạy; không nên so sánh trực tiếp giữa các máy khác nhau nếu chưa kiểm soát các yếu tố này.

## Thành viên

**Group 6 — Computer Vision**

Các thành viên có thể bổ sung tên, mã số sinh viên và phân công tại mục này.
