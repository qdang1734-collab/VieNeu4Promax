# Chuẩn bị giọng kể V4

Chạy trong VieNeu-TTS/finetune/4promax của bản repo trên F, bằng môi trường V4 có sẵn. Cần ffmpeg trên PATH. Dữ liệu lưu ở 4promax/data_versions theo tên mới. Không chạy train trong các bước này.

~~~powershell
$env:VIENEU_4PROMAX_DATA_VERSION='narrator_v1'
$env:TMP='F:/Temp'
$env:TEMP=$env:TMP
$env:NUMBA_CACHE_DIR='F:/Temp/v4-numba'
$env:PYTHONUTF8='1'
python -B import_recordings.py C:/Users/Admin/Downloads --local-asr F:/models/whisper-small
~~~

Thay đường dẫn mẫu bằng thư mục faster-whisper đã có. Có thể thay --local-asr bằng --transcripts F:/transcripts với một file JSONL cùng tên gốc mỗi bản thu, ví dụ 3tieng13p.jsonl. Mỗi dòng là một câu với start, end tính theo giây và text. Không dùng transcript thuần thiếu thời gian. Mặc định dùng cả ba file. Thêm --sources 3tieng13p.mp3 5tieng34p.mp3 để chọn hai, hoặc chỉ ghi một tên. Mỗi lần nhập dùng tên phiên bản mới.

FFmpeg giải mã thành FLAC mono 24 kHz. Không tách nhạc hay tự nhận dạng người nói. Kiểm tra source_report.json và pitch_report.json theo từng mic. Chênh lệch năng lượng dưới 12 dB chỉ gợi ý nghe lại. Không dùng làm bằng chứng có nhiễu. Gain cố định từng clip, tối đa tăng 6 dB. Không chỉnh cao độ. Bản gốc vẫn còn để nghe đối chiếu.

Mở ui.py với cùng biến phiên bản. Nghe bối cảnh và duyệt đúng người, chữ, ranh giới, độ sạch. Lọc high, low, rise, fall, listen_pitch_jump và check_level_change. So với trung vị từng nguồn, lệch hơn 2 bán âm đánh dấu cao/trầm. Cửa sổ 240 ms đổi ít nhất 3 bán âm đánh dấu lên/xuống. Từ 7 bán âm cần kiểm tra kỹ đổi người, nhạc hoặc lỗi quãng tám. pitch_uncertain và contour_uncertain báo thiếu bằng chứng. Giữ cả câu có nhấn tự nhiên, đừng cắt ngay điểm đổi giọng. Loại giọng chồng, nhạc át lời và tiếng ngoài rõ. Không dùng bản V4 làm giọng đích.

Chạy python -B prepare.py để xem gate_status.json sau duyệt. Kiểm tra missing_train_examples và số lượng từng nhóm sau lọc trùng. Các nhãn dùng để chọn mẫu, mô hình học từ âm thanh thật. Không tự nhân bản nhóm hiếm. Đảm bảo đủ mỗi nguồn đã chọn trong từng tập. Mốc chia theo khối 10 phút vẫn giữ như cũ.

V4_PRONUNCIATION trỏ tới JSON UTF-8 gồm cụm gốc và cách đọc đã nghe duyệt, ví dụ {"Roswaal":"Rô wa"}. Dùng cùng file khi chuẩn bị và suy luận. Phân biệt hoa thường, ưu tiên cụm dài trong từng đoạn. Giữ chữ gốc trên phụ đề. Không mặc định đổi Al thành An. Nếu đổi từ điển hãy tạo phiên dữ liệu mới. V4_PARAGRAPH_MS điều chỉnh thời gian nghỉ mục tiêu giữa đoạn, ví dụ 300. Chưa đặt thì giữ hành vi gốc. Nghe cùng câu ở đầu, giữa, cuối bài trước khi chọn. Không ép giọng về một tông.

Bản GitHub không nhất thiết có cache mô hình nền dùng khi mã hóa. Kiểm tra base_path trước lần build sau này.
