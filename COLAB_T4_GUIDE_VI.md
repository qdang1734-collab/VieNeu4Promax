# Hướng dẫn chuẩn bị dữ liệu và huấn luyện VieNeu 4Promax trên Google Colab T4

> **Tuyên bố trung thực về phạm vi kiểm chứng:**
> - Hướng dẫn này và notebook [VieNeu4Promax_Colab_T4.ipynb](VieNeu4Promax_Colab_T4.ipynb) được thiết kế cho **Google Colab GPU T4 (Turing, compute capability 7.5, ~15 GB VRAM)** dựa trên kiểm toán toàn bộ mã nguồn và kiểm thử cục bộ bằng dữ liệu tổng hợp / mô phỏng.
> - **Chưa chạy thử thực tế trên Google Colab T4 trực tiếp** trong quá trình phát triển cục bộ (máy phát triển cục bộ dùng GPU NVIDIA P104-100 CC 6.1, không phải T4). Các phiên bản gói trong [requirements_colab_t4.txt](requirements_colab_t4.txt) cần được kiểm tra lại bằng Mục 1–3 khi mở runtime Colab T4 thực tế.
> - **Không khẳng định giọng mới giống giọng gốc hơn** trước khi hoàn tất duyệt dữ liệu thủ công, chạy huấn luyện thật trên GPU và nghe so sánh mù A/B với bản thu gốc và V4.

---

## 1. Tổng quan quy trình 23 bước trong Notebook

Mở [VieNeu4Promax_Colab_T4.ipynb](VieNeu4Promax_Colab_T4.ipynb) trên Google Colab (chọn **Runtime -> Change runtime type -> T4 GPU**).
Mọi ô có tác động cài đặt, gắn Google Drive, tải mô hình, chạy ASR, build dataset, huấn luyện, đóng gói hoặc xuất kết quả đều có **cờ bật thủ công mặc định `False`** để tránh chạy nhầm:

| Mục | Tên bước trong Notebook | Cờ bảo vệ mặc định | Ghi chú an toàn |
|---|---|---|---|
| 1 | Kiểm tra GPU, RAM và dung lượng | *(chỉ đọc)* | Cảnh báo nếu đĩa trống < 15 GB |
| 2 | Kiểm tra phiên bản Python và CUDA | *(chỉ đọc)* | Kiểm tra `is_bf16_supported(including_emulation=False)` |
| 3 | Kiểm tra thư viện còn thiếu | `RUN_PIP_INSTALL = False` | Kiểm tra trước, chỉ cài gói thiếu |
| 4 | Đọc repo từ ZIP hoặc thư mục người dùng cung cấp | `EXTRACT_REPO_ZIP = False` | Không tự clone hay push |
| 5 | Thiết lập đường dẫn local và Drive | `MOUNT_GOOGLE_DRIVE = False` | Chỉ gắn Drive khi người dùng bật `True` |
| 6 | Kiểm tra mô hình nền | `RUN_MODEL_DOWNLOAD = False` | Khóa đúng revision `61b85e3d937fbbacb387714180e8182823512523` |
| 7 | Kiểm tra codec | `RUN_CODEC_DOWNLOAD = False` | Kiểm tra cả bản ONNX và bản PyTorch cục bộ |
| 8 | Chọn file MP3 | *(chỉ đọc)* | Hỗ trợ chọn 1, 2 hoặc cả 3 file nguồn; giữ nguyên file gốc |
| 9 | Phân tích chất lượng nguồn | `RUN_SOURCE_DIAGNOSTICS = False` | Streaming theo khối, tách `measured` vs `estimated` |
| 10 | Xử lý âm thanh tùy chọn | `RUN_OPTIONAL_AUDIO_CLEANING = False` | Cấu hình riêng từng nguồn; không áp EQ/denoise đồng loạt |
| 11 | ASR | `RUN_ASR_MODEL_DOWNLOAD = False`, `RUN_INGEST_AND_ASR = False` | Hỗ trợ Faster Whisper local (`auto/cuda/cpu`) hoặc JSONL ngoài |
| 12 | Đánh giá cao độ và speaker | `RUN_SPEAKER_VERIFY = False` | Nhãn gợi ý cần duyệt; không ép phẳng cao độ |
| 13 | Duyệt dữ liệu | `LAUNCH_REVIEW_UI = False` | Dùng `colab_review.py` (`ipywidgets`), **không** public Gradio |
| 14 | Kiểm tra dataset | *(chỉ đọc)* | Kiểm tra cổng `prepare.py` và dấu vân tay từ điển phát âm |
| 15 | Build dataset | `RUN_DATASET_BUILD = False` | Chỉ build khi đủ clip người duyệt và không rò rỉ split |
| 16 | Cấu hình train T4 | *(chỉ in lệnh)* | `--precision auto` (chọn FP16 + GradScaler trên T4) |
| 17 | Train | `RUN_TRAINING = False` | Khóa cứng nếu thiếu `release.json` hoặc sai fingerprint |
| 18 | Backup checkpoint | `RUN_CHECKPOINT_BACKUP = False` | Sao lưu nguyên tử checkpoint + `decisions.json` sang Drive |
| 19 | Resume | `RUN_RESUME_TRAINING = False` | `--resume latest`, kiểm tra chặt dataset/precision/dict |
| 20 | Đánh giá heldout | `RUN_HELDOUT_EVAL = False` | Chỉ số teacher-forcing, không thay thế nghe đánh giá |
| 21 | So sánh giọng gốc, V4 và giọng mới | `RUN_COMPARISON_SYNTHESIS = False` | Nghe inline trong Colab + in `phones_for_text` trước infer |
| 22 | Merge và đóng gói | `RUN_MERGE_AND_PACKAGE = False` | Merge FP32 từ best validation adapter, kiểm tra sinh WAV |
| 23 | Xuất kết quả | `RUN_LOCAL_EXPORT = False`, `ENABLE_PUBLISH = False` | Chỉ xuất gói sạch; không bao giờ tự push GitHub/HF |

---

## 2. Mô hình cố định và thư viện (Section 15 — Dependency Audit)

### 2.1. Các mô hình sử dụng (không tự tải khi chưa bật cờ)

| Vai trò | ID mô hình / nguồn chính thức | Revision / ghi chú |
|---|---|---|
| **Mô hình nền TTS** | `pnnbao-ump/VieNeu-TTS-v3-Turbo` | **Bắt buộc khóa revision:** `61b85e3d937fbbacb387714180e8182823512523` |
| **Codec PyTorch (inference)** | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` | Đã có bản cục bộ trong `assets/codec` (revision `6aa02b01e445cc585582cf0ba480bc3ea6c8dd68`) |
| **Codec ONNX (mã hóa dataset)** | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` | Dùng bởi `prepare.py --build` để trích codec target 16-codebook |
| **ASR (tùy chọn)** | `Systran/faster-whisper-large-v3` | Chỉ dùng nếu không nhập transcript JSONL ngoài |

### 2.2. Thư viện bắt buộc vs tùy chọn trên Colab T4

Chi tiết đầy đủ nằm tại [requirements_colab_t4.txt](requirements_colab_t4.txt). Tóm tắt từ kiểm toán `import` toàn repo:

- **Bắt buộc cho chuẩn bị dữ liệu, mã hóa và fine-tune LoRA:**
  - `torch` (dùng sẵn bản CUDA của Colab T4; **không** cài đè `torch==2.11.0+cu128` từ `requirements.txt` gốc nếu không kiểm tra CUDA driver trước!)
  - `peft>=0.13.0` *(Lưu ý quan trọng: `peft` bị thiếu trong `requirements.txt` gốc ở root vì file gốc chỉ dành cho inference!)*
  - `accelerate>=0.34.0`, `transformers>=4.49.0`, `huggingface-hub>=0.26.0`, `safetensors>=0.4.5`, `tokenizers>=0.20.0`, `pyarrow>=17.0.0`, `PyYAML>=6.0`
  - `numpy>=1.26.0,<3.0`, `scipy>=1.11.0`, `soundfile>=0.12.1`, `soxr>=0.5.0`, `librosa>=0.10.2`
  - `onnxruntime>=1.20.0` (khuyến nghị bản CPU cho `speaker_encoder.onnx` và MOSS ONNX để tránh xung đột cuDNN với PyTorch/CTranslate2 trên T4)
  - `kaldi-native-fbank>=1.20` (bắt buộc cho `OnnxSpeakerEncoder`)
  - `sea-g2p>=0.9.1` (bắt buộc để phiên âm tiếng Việt — **CHƯA kiểm chứng trên máy Windows cục bộ vì không có sẵn trong Python 3.11/3.12 cục bộ**)
  - `ipywidgets>=8.0.0`, `matplotlib>=3.8.0` (cho giao diện duyệt `colab_review.py` ngay trong notebook)
  - Công cụ hệ thống: `ffmpeg` và `ffprobe` (bắt buộc vì 3 file nguồn `.mp3` thực tế có thể chứa luồng AAC 44.1 kHz stereo).

- **Tùy chọn (chỉ cài khi cần):**
  - `faster-whisper>=1.1.0` + `ctranslate2>=4.5.0`: chỉ cần khi chạy ASR local trên Colab thay vì nạp transcript JSONL ngoài.
  - `gradio>=5.49.1`: **không cần trên Colab** (chỉ dùng cho giao diện local `127.0.0.1` trên máy riêng).
  - Các công cụ xử lý âm thanh / speaker bên ngoài (**không tự tải hay cài; chỉ tham khảo kho chính thức**):
    - Demucs (tách nhạc/giọng): `https://github.com/facebookresearch/demucs`
    - DeepFilterNet (lọc nhiễu thoại): `https://github.com/Rikorose/DeepFilterNet`
    - SpeechBrain (xác minh speaker bổ sung): `https://github.com/speechbrain/speechbrain`

### 2.3. Cảnh báo tương thích & xung đột phiên bản đã biết (và các điểm chưa kiểm chứng)

1. **`requirements.txt` gốc vs Colab T4:** File `requirements.txt` ở thư mục gốc (`torch==2.11.0`, `transformers==5.17.0`, `gradio==6.29.1`, `onnxruntime==1.30.0`, `librosa==1.0.0`, `huggingface-hub==1.30.0`, `sea-g2p==0.10.0`) được khóa cho môi trường inference RTX 4060 Ti CUDA 12.8 và **thiếu `peft`**. Không nên chạy `pip install -r requirements.txt` nguyên trạng trên Colab T4 vì có thể xung đột với CUDA/PyTorch sẵn có của Colab.
2. **`numpy` 2.x vs `librosa` / `numba` / `scipy`:** Một số phiên bản `numba`/`librosa` cũ lỗi với `numpy>=2.0`. Nếu Mục 3 báo lỗi khi import `librosa`, hãy kiểm tra phiên bản `numpy` sẵn của Colab trước khi nâng cấp.
3. **`ctranslate2` / `faster-whisper` và CUDA/cuDNN:** `ctranslate2` trên GPU đòi hỏi đúng phiên bản `cuDNN` (thường cuDNN 9 với CUDA 12). Nếu thiếu thư viện `.so` cuDNN tương thích, `--asr-device auto` sẽ tự ghi log rõ ràng và lùi về `cpu` (`int8`); còn `--asr-device cuda` sẽ báo lỗi ngay để bạn chủ động xử lý.
4. **`transformers` 4.x vs 5.x và `trust_remote_code=True`:** Mô hình MOSS codec và VieNeu v3 Turbo dùng mã tùy chỉnh. Phiên bản cài trên Colab cần kiểm tra lại bằng Mục 6–7 (trạng thái hiện tại: **chưa kiểm chứng trên Colab T4 thật**).
5. **`sea-g2p`:** Không có sẵn trên máy phát triển cục bộ nên kết quả phiên âm thực tế của `sea-g2p` cần kiểm tra ngay ở Mục 14 trên Colab trước khi build dataset.

---

## 3. Duyệt dữ liệu ngay trong Colab (không public link)

Ở **Mục 13**, đặt `LAUNCH_REVIEW_UI = True` để mở `colab_review.py`:
- Nghe **clip** và nghe **ngữ cảnh trước/sau ±3 giây** cắt trực tiếp từ bản thu gốc (không nạp toàn bộ file dài vào RAM).
- Xem biểu đồ **cao độ (Pitch Hz)** và **âm lượng (Volume dB)**, kèm đầy đủ cảnh báo **nhiễu**, **clipping**, **mic**, **speaker** và **lỗi cứng**.
- Lọc nhanh theo `english`, `foreign_name`, `low`, `high`, `emphasis`, loại cảnh báo, trạng thái hoặc từ khóa.
- Chỉnh transcript và bấm **Xem trước** để kiểm tra chuỗi 4 bước `display_text -> spoken_text -> normalized_text -> phonemes` cùng danh sách tên riêng chưa chốt phát âm.
- **Chấp nhận (Approve)** chỉ hoạt động cho **từng clip một**, bắt buộc tích đủ 4 mục (`transcript_ok`, `speaker_ok`, `audio_ok`, `boundary_ok`), nhập tên người duyệt, ghi chú, không có lỗi cứng và SHA-256 audio còn khớp.
- Mọi thao tác (`Approve`, `Reject`, `Skip`, `Suggest Recut`) ghi **ngay lập tức** vào `decisions.json` (ghi nguyên tử) kèm `review_session.json`. Nếu Colab bị ngắt giữa chừng, chỉ cần chạy lại Mục 4 -> 5 -> 13 để tiếp tục đúng vị trí cũ mà không mất quyết định đã lưu.
- Nhớ sao lưu `decisions.json` sang Google Drive định kỳ (Mục 18)!

---

## 4. Huấn luyện an toàn trên T4, Backup và Resume

### Cấu hình khuyến nghị cho T4 (15 GB VRAM)
- `--precision auto` -> tự chọn **FP16 + GradScaler** (vì T4 CC 7.5 không có BF16 phần cứng gốc). **Không đặt `--precision bf16`** trên T4 (trainer sẽ chủ động từ chối với thông báo lỗi rõ ràng).
- `--batch-size 1 --grad-accum 16`, `--rank 32`, `--target all` (hoặc `--target backbone` nếu muốn giảm VRAM/overfit), `--lr 3e-5`, `--max-grad-norm 1.0`, `--max-consecutive-overflows 10`.
- `--sampler-mode balanced --max-sample-repeat 3`: cân bằng nhóm prosody/cảm xúc chỉ trên **tập TRAIN** với giới hạn lặp tối đa; `validation` và `heldout` luôn giữ nguyên bản.
- `--drive-backup-dir <thư mục trên Drive>`: tự sao lưu checkpoint đã kiểm chứng sang Drive.

### Khi Colab ngắt kết nối (Disconnect)
1. Mở lại runtime T4 -> chạy Mục 1–5 (gắn lại Drive nếu cần).
2. Nếu runtime mới chưa có `4promax/runs/<RUN_NAME>`, bật `RESTORE_FROM_DRIVE_FIRST = True` ở Mục 19.
3. Đặt `RUN_RESUME_TRAINING = True` với `RESUME_TARGET = "latest"` -> trainer tự khôi phục LoRA, optimizer, scheduler, GradScaler, con trỏ epoch/sample, sampler và toàn bộ RNG sau khi xác minh khớp `dataset_fingerprint`, `precision`, `base_revision` và `pronunciation_dict_fingerprint`.

---

## 5. Xử lý sự cố thường gặp (Troubleshooting)

| Triệu chứng | Nguyên nhân phổ biến | Cách xử lý |
|---|---|---|
| `BF16 is not natively supported on this GPU` | Dùng `--precision bf16` trên T4 (CC 7.5) | Đổi sang `--precision auto` hoặc `--precision fp16` |
| `Consecutive FP16 gradient overflows exceeded limit` | Learning rate quá cao hoặc clip có audio/label bất thường | Giảm `--lr` (ví dụ từ `5e-5` xuống `2e-5` hoặc `1e-5`), kiểm tra clip đầu vào |
| `CUDA out of memory (OOM)` trên T4 | `batch_size > 1`, clip dài quá 20s hoặc GPU còn giữ model ASR | Chắc chắn `--batch-size 1`, giải phóng model ASR trước khi train, dùng `--target backbone` hoặc `--rank 16` |
| `Resume configuration / dataset / pronunciation_dict mismatch` | Đã sửa dataset, từ điển phát âm hoặc precision sau khi tạo checkpoint | Không ép resume chéo; tạo `RUN_NAME` mới (hoặc khôi phục đúng bản dataset/từ điển cũ) |
| `DATA REVIEW GATE CLOSED` | Chưa đủ clip được người duyệt (tối thiểu 100 train / 20 val / 20 heldout và đủ từng nguồn) hoặc có trùng/overlap | Quay lại Mục 13 duyệt thêm hoặc xử lý clip chồng biên |
| `ffprobe` báo `.mp3` là `aac` 44.1 kHz | File đầu vào lưu luồng AAC dưới đuôi `.mp3` | Bình thường; đảm bảo có `ffmpeg` trên PATH (Mục 2) |
| Faster Whisper rơi về CPU khi `--asr-device auto` | Thiếu cuDNN tương thích với `ctranslate2` trên runtime Colab | Xem log Mục 11; dùng JSONL ngoài nếu đã tách ASR riêng hoặc cài đúng `ctranslate2`/cuDNN |
| `ModuleNotFoundError: No module named 'sea_g2p'` | Chưa cài `sea-g2p` trên Colab | Bật `RUN_PIP_INSTALL = True` ở Mục 3 và kiểm tra lại ở Mục 14 |
| File `assets/codec/model-*.safetensors` nhỏ hơn 1 KB | Tải repo bằng GitHub Download ZIP chứa Git LFS pointer | Clone bằng `git lfs pull` hoặc bật `RUN_CODEC_DOWNLOAD = True` ở Mục 7 |

## Bổ sung sau kiểm tra Codex

Chỉ bật ENABLE_CHECKPOINT_BACKUP khi muốn lưu checkpoint lên Drive đã gắn. SAVE_PRIVATE_DATA_BEFORE_TRAIN lưu riêng toàn bộ phiên dữ liệu gồm cả âm thanh đã cắt trước lúc chạy train. BACKUP_PRIVATE_DATASET trong mục 18 cũng cho phép lưu phiên đang duyệt. Mỗi lần lưu tạo một bản đầy đủ, cần đủ dung lượng. Metadata riêng không đủ để khôi phục.

Trên runtime mới, đặt lại đúng thư mục dự án, phiên dữ liệu, nguồn MP3 và từ điển. Bật RESTORE_PRIVATE_DATA ở mục 5 trước khi chẩn đoán hay nhập lại. Giữ các ô nhập, build và train mới tắt. Dùng mục 19 để phục hồi checkpoint của chính bạn với cùng cấu hình và số bước dự kiến. Không nhập lại vào phiên đã có quyết định duyệt. Chưa thử trên Drive thật.
