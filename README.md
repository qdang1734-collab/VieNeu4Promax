# VieNeu 4Promax

Bản fine-tune có giám sát dành riêng cho một người nói tiếng Việt.

## Tải và chạy

Cài Git LFS (`git lfs install`) và đăng nhập GitHub để truy cập repo private.
Tải bằng Git (không dùng nút Download ZIP vì ZIP có thể chỉ chứa LFS pointers):

```sh
git clone git@github.com:qdang1734-collab/VieNeu4Promax.git
```

Mở thư mục `VieNeu4Promax`, chạy một lệnh:

```sh
python setup.py
```

Installer tự tải các model còn là LFS pointer nếu máy có Git LFS và quyền repo.

## Archive độc lập

Nếu được cung cấp archive `VieNeu4Promax-<run>.tar.gz`, tải và giải nén nó.
Trong thư mục vừa giải nén, chạy một lệnh:

```sh
python setup.py
```

Trên Windows có thể dùng `py -3.12 setup.py`. Giao diện tiếng Việt mở ở
http://localhost:7860. Những lần sau vẫn dùng cùng lệnh, không cài lại nếu
dependency không đổi. Đổi cổng bằng `python setup.py --port 7861`.

Yêu cầu: Python 3.12, Windows x64 hoặc Linux x64, NVIDIA GPU có driver
tương thích CUDA 12.8, Internet cho lần cài thư viện đầu tiên, dung lượng
trống khoảng 12 GB. Đã dùng trên RTX 4060 Ti 16 GB; chưa kiểm chứng Windows
hoặc GPU khác. Máy không có NVIDIA GPU và macOS chưa được hỗ trợ trong
bản đóng gói này. Installer không cài hoặc sửa driver hệ thống.

Gói chứa model đã merge, speaker anchor cố định và codec MOSS cần cho
inference. MOSS chỉ là codec, không thay model TTS. Không cần server cũ,
audio tham chiếu, dataset, supervisor hoặc adapter cũ. Không tự train.
UI chỉ nghe trên localhost, không mở public tunnel.

`python setup.py --check` kiểm tra SHA-256 mà không cài gì.
`python setup.py --install-only` chỉ cài và kiểm tra GPU.

Không cần GitHub CLI hay token trong mã nguồn. Clone repo private cần
quyền GitHub trên máy mới; deploy key của server không được đưa vào gói.

## Mã nguồn và dữ liệu riêng

Git chứa mã và thông tin phiên bản. Model lớn được lưu qua Git LFS,
không lưu binary lớn trong lịch sử Git thông thường. Không đưa audio thu âm, transcript dataset,
khóa/token, checkpoint huấn luyện hoặc log cá nhân vào repo.
Repo private được khuyến nghị vì model và speaker anchor mang giọng riêng.
Mã VieNeu gốc có giấy phép Apache-2.0; xem `VieNeu-TTS/LICENSE` và NOTICE.

Đây là bản hiện hành đã train nối. Transcript được sàng lọc tự động theo
chấp thuận của chủ dự án, chưa phải toàn bộ ground truth đã nghe duyệt;
không tuyên bố đã train đủ cả tám giờ hoặc đã vượt đánh giá nghe A/B.

## Đồng bộ

Chỉ đẩy các thay đổi đã kiểm tra và được chọn rõ ràng, không dùng `git add .`
trên workspace chứa dữ liệu riêng. Không force-push. Model mới chỉ được
phát hành sau khi training hoàn tất và inference kiểm tra thành công.
Trên server gốc, workflow tự đồng bộ model hoàn tất vào checkout phát hành
đã cấu hình. Nếu lỗi mạng/quyền, model vẫn dùng được tại server; xem
`4promax/github_sync_status.json` và chạy lại bước đồng bộ. Installer trên
máy người dùng không tự train hoặc tự upload.
