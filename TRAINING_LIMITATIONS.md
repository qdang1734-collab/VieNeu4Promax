# Giới hạn kỹ thuật & tuyên bố trung thực (Training Limitations)

Tài liệu này ghi nhận trung thực các giới hạn kỹ thuật, phạm vi chưa được kiểm chứng trực tiếp trên Google Colab T4 và những điều **không được phép tuyên bố quá mức** đối với quy trình VieNeu 4Promax hiện tại.

---

## 1. Chưa kiểm chứng thực tế trên Google Colab T4 trực tiếp

- Toàn bộ quá trình nâng cấp và kiểm thử được thực hiện cục bộ trên máy Windows có GPU **NVIDIA P104-100 (Pascal, compute capability 6.1, 8 GB VRAM)** — **không phải NVIDIA Tesla T4 (Turing, compute capability 7.5, 15 GB VRAM)** và **không phải runtime Linux của Google Colab**.
- Không có lượt huấn luyện thật (real fine-tuning), không có lượt tải model/codec/ASR thật, không có lượt gắn Google Drive thật và không có lượt chạy notebook thực tế trên Google Colab T4 nào được thực hiện trong phiên này.
- Các cơ chế tương thích T4 (`--precision auto` -> FP16 + GradScaler, chặn `--precision bf16`, phát hiện gradient overflow, lưu/khôi phục checkpoint nguyên tử, sao lưu sang thư mục Drive mô phỏng) mới chỉ được kiểm chứng bằng **mô phỏng phần cứng (mock) và mô hình PyTorch nhỏ tổng hợp**.
- Do đó, khi chạy lần đầu trên Google Colab T4 thực tế, cần chạy kiểm tra cẩn thận từng mục 1–3, 6–7, 14–16 và thử một đợt ngắn trước khi huấn luyện dài.

---

## 2. Hạn chế của FP16 + GradScaler trên T4 so với BF16 phần cứng

- GPU Tesla T4 (CC 7.5) **không có BF16 phần cứng gốc** (một số phiên bản PyTorch trả `torch.cuda.is_bf16_supported() == True` nhờ giả lập phần mềm rất chậm hoặc không an toàn; mã nguồn đã sửa sang kiểm tra `including_emulation=False` và compute capability `>= 8.0`).
- Trên T4, `--precision auto` sử dụng **FP16 với `GradScaler`** (giữ master weights, LoRA, norm và loss ở FP32, gọi `unscale_` trước `clip_grad_norm_`, bỏ qua `optimizer.step()` và `scheduler.step()` khi gặp gradient overflow).
- So với BF16 trên RTX 4060 Ti / A100 / L4:
  - FP16 có dải số mũ hẹp hơn, dễ gặp overflow ở những bước đầu hoặc khi `lr` cao.
  - Nếu gặp overflow liên tiếp vượt ngưỡng `--max-consecutive-overflows`, huấn luyện sẽ chủ động dừng an toàn (không ghi đè `best_adapter`) — người dùng cần hạ `lr` hoặc kiểm tra dữ liệu.
  - Tốc độ thực tế và mức tiêu thụ VRAM đỉnh (peak VRAM) trên T4 15 GB với full `VieNeu-TTS-v3-Turbo` (124M tham số + LoRA rank 32 + gradient checkpointing) **chưa được đo thực nghiệm** trong phiên này.

---

## 3. Giới hạn của môi trường Google Colab (Disconnect, Drive, Ổ đĩa)

- **Ngắt kết nối phiên (Colab timeout / idle disconnect):** Colab miễn phí hoặc Pro đều có thể thu hồi GPU bất ngờ, xóa toàn bộ dữ liệu trên `/content`. Người dùng bắt buộc phải dùng `--drive-backup-dir` hoặc chạy Mục 18 để sao lưu checkpoint và `decisions.json` sang Google Drive đã gắn.
- **Độ trễ I/O Google Drive:** Không nên đặt thư mục đọc/ghi WAV tạm hay decode FLAC trực tiếp trên Drive vì rất chậm và dễ lỗi I/O; hãy xử lý trên đĩa cục bộ `/content` và chỉ sao lưu checkpoint / metadata sang Drive.
- **Ràng buộc nghiêm ngặt khi Resume:** `--resume latest` yêu cầu khớp tuyệt đối `dataset_fingerprint`, `precision`, `base_revision` và `pronunciation_dict_fingerprint`. Nếu đổi dataset, sửa từ điển phát âm hoặc đổi precision giữa chừng, không thể resume tiếp cùng run — phải tạo `RUN_NAME` mới.
- **Dung lượng đĩa tạm:** Giải mã 3 file dài (~14,27 giờ tổng cộng) kết hợp cache mô hình nền, codec và checkpoint có thể tiêu tốn hàng chục GB đĩa tạm; cần theo dõi cảnh báo ở Mục 1 và xử lý theo từng nguồn hoặc dọn file tạm hợp lý.

---

## 4. Thư viện thiếu trong môi trường cục bộ & phụ thuộc chưa kiểm chứng

Trong môi trường Windows phát triển cục bộ (Python 3.11 và Python 3.12), các gói sau **không được cài đặt** nên chỉ có thể kiểm tra cấu trúc mã nguồn / mock, chưa chạy thực thi thật với gói gốc:
- **`sea-g2p`**: chưa kiểm chứng output phiên âm G2P thực tế trên máy cục bộ. Phải kiểm tra ngay trên Colab (Mục 14) xem `sea-g2p` xử lý tiếng Việt + tên riêng (`Al`, `Abel`, `Re:Zero`, `Mizelda`, ...) ra sao trước khi build dataset.
- **`peft` và `accelerate`**: thiếu cục bộ (`peft` cũng thiếu trong `requirements.txt` gốc của repo); cần cài trên Colab qua `requirements_colab_t4.txt`.
- **`faster-whisper` và `ctranslate2`**: thiếu cục bộ; tương thích CUDA/cuDNN trên Colab T4 thật có thể khác nhau tùy bản image Colab hiện hành (nếu lỗi cuDNN, `--asr-device auto` sẽ lùi về CPU chậm hơn nhiều).
- **`kaldi-native-fbank`**: thiếu cục bộ (cần cho `OnnxSpeakerEncoder` thật).
- **`ipywidgets` và `nbformat`**: thiếu cục bộ; toàn bộ logic `colab_review.py` đã kiểm thử qua `ColabReviewController` headless, còn việc hiển thị widget trực quan trên trình duyệt Colab cần xác nhận trực tiếp khi mở notebook.
- **Công cụ âm thanh tùy chọn (`Demucs`, `DeepFilterNet`, `SpeechBrain`)**: không cài đặt, không tải model và không chạy thử trong phiên này; chỉ cấu hình giao diện gọi tùy chọn và ghi rõ địa chỉ kho chính thức.

---

## 5. Bắt buộc duyệt dữ liệu thủ công & giới hạn của chỉ số tự động

- **ASR không phải ground truth:** kể cả khi ASR có độ tin cậy cao, vẫn có thể sai tên riêng, từ tiếng Anh, số, dấu câu hoặc cảm thán ngắn.
- **Nhãn cao độ / cảm xúc / speaker chỉ là gợi ý (`tags_require_review: true`):** pYIN F0 có thể sai quãng tám (octave error) hoặc bỏ sót vùng khàn/thì thầm (`pitch_uncertain`); độ tương đồng cosine speaker có thể giảm do đổi micro hoặc nhạc nền chứ không nhất thiết là đổi người nói.
- **Các chỉ số `estimated` (nhiễu nền, vang, nhạc nền, chồng tiếng) chỉ là tín hiệu ước lượng** giúp ưu tiên nghe kiểm tra, không thay thế đôi tai người duyệt.
- **Không hỗ trợ duyệt hàng loạt tự động:** người dùng cần dành thời gian nghe duyệt thủ công đủ số lượng clip sạch trước khi cổng `prepare.py --build` mở khóa.

---

## 6. Không khẳng định giọng mới tốt hơn trước khi train và nghe so sánh thật

- **Tuyệt đối không tuyên bố giọng mới giống giọng gốc hơn, tự nhiên hơn hay hết lỗi phát âm** cho đến khi:
  1. Dữ liệu đã được người nghe duyệt sạch (không lấy V4 làm chuẩn).
  2. Quá trình huấn luyện thực tế trên GPU hoàn tất, chọn best checkpoint theo validation và merge sạch.
  3. Thực hiện nghe so sánh mù (A/B) trực tiếp giữa **giọng gốc**, **V4 (`v4_legacy` & `v5_natural`)** và **model mới** trên cùng bộ câu kiểm thử (tên riêng `Al`/`Abel`/`Roswaal`/`Mizelda`, từ tiếng Anh trong câu Việt, chuyển tông, ngắt nghỉ, âm cuối và cảm thán).
- Giá trị `validation loss`, `heldout loss` hay `acc_cb0` thấp hơn **không tự động bảo đảm** chất lượng phát âm hoặc độ giống giọng tốt hơn khi nghe thực tế.
- Lưu ý thêm: hai tập `validation`/`heldout` cũ nếu tái sử dụng qua nhiều vòng đánh giá sẽ không còn là tập kiểm thử hoàn toàn độc lập; với bộ dữ liệu đa MP3 mới cần giữ chia tách khối nguồn chặt chẽ và kiểm nghe trên cả câu mới ngoài tập thu.
