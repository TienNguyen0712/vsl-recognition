# Nhận dạng ngôn ngữ ký hiệu Việt Nam từ keypoint

Đoán một từ trong 100 từ ngôn ngữ ký hiệu Việt Nam từ một đoạn video ngắn, và chạy demo trực tiếp bằng webcam trên laptop, không cần GPU.

Mỗi khung hình được MediaPipe đọc thành tọa độ khung xương và hai bàn tay, chuẩn hóa thành vector 142 số. Chuỗi 30 khung hình được đưa vào một mạng GRU hai chiều để trả về ba từ có xác suất cao nhất.

## Kết quả

Trên tập kiểm tra gồm 422 video, mỗi từ có khoảng 4 video:

| Mô hình | Top-1 | Top-3 |
|---|---|---|
| Logistic Regression trên trung bình và độ lệch chuẩn, C = 1 | 0,860 | 0,936 |
| GRU hai chiều, 531 nghìn tham số | 0,870 | 0,922 |

Với 422 video, sai số khoảng ±3 điểm phần trăm, nên hai mô hình xem như ngang nhau. Với khoảng 20 video mỗi từ, giới hạn nằm ở lượng dữ liệu.

Trên 15 clip tự quay bằng webcam, gồm 5 từ, mỗi từ 3 lần:

| Lần thử | Top-1 | Top-3 |
|---|---|---|
| Quay lần đầu | 5/15 | 5/15 |
| Lật gương video | 7/15 | 9/15 |
| Quay lại, ký đúng tay | 9/15 | 10/15 |

Mô hình phân biệt tay trái và tay phải. Khi bắt chước video mẫu, người học dễ làm như soi gương và dùng nhầm tay. Con số 9/15 là ước lượng lạc quan: 5 từ được chọn vì mô hình nhận tốt nhất, lần quay lại đã điều chỉnh sau khi biết kết quả, và chỉ có một người ký.

## Cài đặt

Cần Python 3.13 và một webcam. Trên Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Hai file mô hình MediaPipe đã có sẵn trong thư mục `models`.

## Chạy demo

Demo cần file `results/gru.pt`. File này không được đưa lên repo, nên cần huấn luyện một lần theo mục bên dưới, hoặc chép file `gru.pt` có sẵn vào thư mục `results`.

```powershell
python scripts/demo.py
```

Bấm phím cách, chờ đếm ngược 3 giây, rồi ký một từ trong 3 giây. Màn hình hiện ba từ đoán kèm độ tự tin. Bấm `q` để thoát. Tay trái của người ký được tô đỏ, tay phải tô xanh.

Chạy trên một file video thay cho webcam:

```powershell
python scripts/demo.py --video duong/dan/toi/video.mp4
```

Các tùy chọn khác: `--cam` chọn số thứ tự webcam, `--seconds` đổi thời lượng ghi, `--model` chọn file mô hình khác.

Mẹo khi demo: đứng sao cho thấy rõ hai vai và hai tay, ánh sáng chiếu từ phía trước, và ký bằng đúng tay như người trong video mẫu.

## Tái tạo kết quả

Chạy các notebook theo thứ tự:

| Bước | Notebook | Đầu ra |
|---|---|---|
| 1 | `01_data.ipynb`: tải dữ liệu từ Hugging Face, sửa nhãn, bỏ file trùng, chia tập | `data/meta_clean.csv`, `data/splits.json` |
| 2 | `02_keypoints.ipynb`: trích keypoint 2.806 video, phân tích video thiếu tay | `data/keypoints.npz` |
| 3 | `04_train.ipynb`: huấn luyện Logistic Regression và GRU, chấm trên tập kiểm tra | `results/gru.pt` |
| 4 | `03_webcam.ipynb`: chấm điểm các clip webcam tự quay | bảng kết quả webcam |

Bước 2 mất khoảng 4,8 giây mỗi video trên CPU và được chạy song song bằng nhiều tiến trình. Cách chia tập được cố định trong `data/splits.json` với seed 42.

Quay clip webcam để chấm điểm, ví dụ 5 từ, mỗi từ 3 lần:

```powershell
python scripts/record.py --person ten --takes 3 --words nho truong-hoc nghi-ngoi rau chan
```

Clip được lưu vào `data/webcam/raw` với tên dạng `ten_tu_lan.mp4`, nên nhãn được gán tự động. Khi quay: phím cách để bắt đầu, `r` để quay lại clip vừa rồi, `s` để bỏ qua từ, `q` để thoát.

Chạy kiểm thử:

```powershell
python -m pytest
```

## Cấu trúc thư mục

```
vsl/            mã dùng chung
  data.py       sửa nhãn, mã video gốc, chia tập
  extract.py    chạy MediaPipe, gán tay trái và tay phải
  features.py   vector 142 số mỗi khung hình, đưa chuỗi về 30 khung hình
  models.py     mạng GRU hai chiều
  train.py      vòng huấn luyện có dừng sớm
scripts/
  demo.py       demo webcam hoặc file video
  record.py     quay clip webcam có đếm ngược
notebooks/      các bước khám phá, trích xuất, huấn luyện, chấm webcam
tests/          14 bài kiểm thử
models/         mô hình MediaPipe Pose Landmarker lite và Hand Landmarker
web/labels.json danh sách 100 nhãn
```

## Các điểm xử lý dữ liệu đáng chú ý

- Tên thư mục trong file nén bị lỗi mã hóa tiếng Việt. Nhãn được chuẩn hóa NFC, sau đó 9 ký tự lỗi được sửa bằng cách mã hóa lại theo Mac Roman và giải mã theo cp437.
- 1.069 file có hậu tố `_1`, `_2` giống hệt bản gốc từng byte. Chỉ 2.806 video gốc được giữ lại, và việc chia tập dựa trên mã video gốc để bản sao không lọt sang tập kiểm tra.
- Tọa độ được dời gốc về trung điểm hai vai và chia cho độ rộng vai. Trục x được nhân theo tỉ lệ khung hình, để video 224×224 và webcam 640×480 có cùng đơn vị.
- Tay trái và tay phải được gán theo cổ tay gần nhất trên khung xương, không dùng nhãn tay của MediaPipe.

## Hạn chế

- Bộ dữ liệu không có mã người ký, nên một người có thể xuất hiện ở cả tập huấn luyện và tập kiểm tra. Con số trên tập kiểm tra có thể cao hơn thực tế với người mới.
- MediaPipe bỏ sót bàn tay ở khoảng 17% khung hình, nhất là khi tay ở gần mặt.
- Đánh giá webcam mới có một người ký và 15 clip.

Hướng tiếp theo: lật gương dữ liệu khi huấn luyện để mô hình không phụ thuộc tay thuận, thêm người ký, tìm một tập kiểm tra độc lập, và đưa demo lên trình duyệt.

## Dữ liệu và giấy phép

Bộ dữ liệu [ViSignLanguage-Video](https://huggingface.co/datasets/star092304/ViSignLanguage-Video) của PTIT, giấy phép CC-BY-4.0. Video không được đưa vào repo; notebook 01 tự tải về thư mục `data`.

Clip webcam tự quay chỉ được dùng trên máy cá nhân và không được công bố. Repo chỉ chứa kết quả chấm điểm.

Các thư viện chính: MediaPipe, OpenCV, PyTorch, scikit-learn.
