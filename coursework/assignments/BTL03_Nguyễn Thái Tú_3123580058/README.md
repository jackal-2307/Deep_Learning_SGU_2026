# Các ví dụ đã chuyển đổi sang PyTorch

Thư mục này chứa mã mô hình đã chuyển đổi, các bài kiểm thử, tệp trọng số
đã huấn luyện, hình ảnh kết quả và báo cáo dự án.

## Cài đặt

Chạy các lệnh sau từ thư mục `BTL03_report`:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_*.py
```

## Huấn luyện

```powershell
python src\train.py --task mnist_mlp --epochs 5
python src\train.py --task mnist_cnn --epochs 5
python src\train.py --task mnist_cnn_lstm --epochs 1 --batch-size 64 --cpu
python src\train.py --task vehicle --epochs 5 --cpu
python src\dataset_examples.py segnet --epochs 5 --batch-size 8 --cpu
python src\dataset_examples.py vehicle --epochs 5 --batch-size 128 --cpu
```

Các checkpoint sau huấn luyện được lưu trong `checkpoints`. Khi cần, MNIST
sẽ được tải xuống thông qua torchvision. Nếu thư mục dữ liệu
`..\PyTorch\data` có sẵn, các tập lệnh sẽ sử dụng thư mục đó; nếu không, hãy
đặt dữ liệu trong thư mục `data` bên cạnh thư mục này. Với chương trình huấn
luyện SegNet và chương trình huấn luyện xe dùng bộ dữ liệu, có thể dùng tùy
chọn `--root` để chỉ định vị trí dữ liệu khác.

Chương trình SegNet cần đường dẫn gốc chứa các thư mục `train` và `test`.
Chương trình xe cần đường dẫn gốc chứa các thư mục `vehicles` và
`non-vehicles`. Các tệp nén ban đầu nằm trong tài liệu khóa học tại
`..\examples`.

## Trực quan hóa kết quả nhận diện xe

Lệnh mặc định sử dụng checkpoint và ảnh đầu vào có sẵn trong thư mục:

```powershell
python src\vehicle_heatmap.py
```

Ảnh kết quả mặc định được lưu tại `figures\vehicle_heatmap.jpg`. Có thể thay
đổi đường dẫn bằng các tùy chọn `--checkpoint`, `--image` hoặc `--output`.

## Nội dung thư mục

- `src\pytorch_models.py`: các mô hình MLP, CNN, CNN phân loại giới tính và
  cảm xúc, Gaussian MLP, CNN+LSTM, SegNet và bộ phân loại xe.
- `src\train.py`: chương trình huấn luyện MNIST, CNN+LSTM và bộ phân loại xe.
- `src\dataset_examples.py`: chương trình huấn luyện SegNet và mô hình xe
  bằng bộ dữ liệu.
- `tests\test_models.py`: kiểm thử kích thước đầu ra của các mô hình.
- `checkpoints\`: trọng số mô hình đã huấn luyện.
- `figures\`: biểu đồ thí nghiệm và hình ảnh minh họa kết quả.
- `reports\`: báo cáo tổng kết dự án 

Các bộ dữ liệu huấn luyện giới tính và cảm xúc không được cung cấp; do đó,
mã mô hình đã được cài đặt nhưng chưa thể huấn luyện.
