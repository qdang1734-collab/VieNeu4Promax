# Hướng dẫn chất lượng dữ liệu, phân tích giọng và duyệt thủ công (VieNeu 4Promax)

> **Nguyên tắc cốt lõi:** Chất lượng giọng sau fine-tune phụ thuộc chủ yếu vào **độ sạch, tính đồng nhất người nói, độ chính xác transcript và độ tự nhiên của ranh giới câu** trong tập dữ liệu — quan trọng hơn nhiều so với việc tăng số bước train hay tăng LoRA rank. **Tuyệt đối không dùng âm thanh do model V4 tự sinh làm dữ liệu giọng mục tiêu.**

---

## 1. Nạp nhiều file MP3 nguồn (Multi-MP3 Ingest)

Pipeline `import_recordings.py` hỗ trợ nạp **1, 2 hoặc cả 3 file nguồn** (ví dụ `3tieng13p.mp3`, `5tieng27p.mp3`, `5tieng34p.mp3`) với các đặc tính sau:
- **Giữ nguyên file gốc:** không bao giờ ghi đè, cắt phá hủy hay xóa bản thu gốc.
- **Giải mã theo luồng giới hạn bộ nhớ (streaming chunked decode):** đọc từng khối ngắn (`--chunk-sec`, mặc định 90s) có **vùng chồng lấp** (`--overlap-sec`, mặc định 15s) nên không bao giờ nạp cả 14 giờ audio vào RAM và không làm rơi câu vắt qua ranh giới khối hay cắt cụt phụ âm đầu/cuối.
- **Hỗ trợ khác tần số lấy mẫu & định dạng thực tế:** kết quả kiểm tra `ffprobe` và đọc mẫu thử read-only trong bộ nhớ trên 3 file thực tế (`3tieng13p.mp3`, `5tieng27p.mp3`, `5tieng34p.mp3`) cho thấy chúng thực chất là luồng **AAC 44.1 kHz stereo** (~14,27 giờ tổng cộng). Ngoài ra, chỉ số vân tay âm học (`acoustic_fingerprint`) phát hiện đoạn intro lặp giữa `5tieng27p.mp3` và `5tieng34p.mp3` khớp `0.9302`, trong khi `3tieng13p.mp3` có mức nền nhiễu chênh khoảng `~5.75 dB` (phù hợp với ghi nhận trong `Gop_y_V4.txt`). Vì vậy pipeline dùng `ffmpeg` ống dẫn (pipe) có giới hạn bộ nhớ, có đường dự phòng `soundfile`/`wave` cho file WAV/FLAC.
- **Khắc phục lỗi chồng mốc thời gian ASR:** các đoạn ASR có mốc thời gian chồng nhẹ sẽ được xử lý/tách biên hợp lý thay vì âm thầm loại bỏ mất lời thoại.
- **Hỗ trợ tiếp tục sau gián đoạn (`--resume`):** lưu trạng thái ingest theo từng nguồn/khối để khôi phục an toàn nếu Colab ngắt kết nối.
- **Truy vết đầy đủ (provenance):** mỗi clip lưu `source`, `original_start`, `original_end`, `audio_sha256`, `fingerprint`, và mỗi đoạn bị loại đều ghi rõ lý do từ chối.

---

## 2. Phân tích chất lượng nguồn & microphone: `measured` vs `estimated`

Mỗi bản thu nguồn phải được phân tích **độc lập** bằng `audio_diagnostics.py` (không gộp chung rồi áp một bộ lọc cho tất cả, vì nhạc nền và microphone giữa các tập có thể khác nhau — đúng như ghi chú trong `Gop_y_V4.txt`).

Báo cáo phân biệt rạch ròi 2 nhóm chỉ số (khớp schema thực tế của `audio_diagnostics.py`):
- **Chỉ số đo trực tiếp (`measured`):**
  - `rms`, `peak`, tỷ lệ & số mẫu clipping (`clipping_rate`, `clipping_count`)
  - Độ dài khoảng im lặng đầu/cuối (`head_silence_sec`, `tail_silence_sec`, `silence_fraction`)
  - Biến thiên âm lượng trong cùng câu nói (`intra_utterance_level_range_db`)
  - Trọng tâm phổ (`spectral_centroid_hz`), phân bố năng lượng theo dải tần (trầm / trung / cao), độ cân bằng phổ (`spectral_balance`)
  - Tần số lấy mẫu, số kênh, thời lượng thực.
- **Chỉ số ước lượng (`estimated` — chỉ mang tính cảnh báo để nghe lại, KHÔNG phải bằng chứng tuyệt đối):**
  - Nền nhiễu ước lượng (`noise_floor_db`) và độ lớn lời nói ước lượng (`speech_loudness_db`), dải động ước lượng (`dynamic_range_db`)
  - Chỉ báo khả năng có **vang phòng (`reverb_suspected`)**, **nhạc nền (`background_music_suspected`)**, hoặc **chồng tiếng (`overlap_speech_suspected`)**.

### Quy tắc xử lý âm thanh theo từng nguồn (`source_cleaning.py`)
1. **Không áp EQ / nén động / khử nhiễu mạnh đồng loạt** lên toàn bộ các file — dễ làm giọng bị "nhựa", mất tiếng thở tự nhiên và cụt âm cuối.
2. Cho phép bật cấu hình bảo thủ riêng theo từng file nguồn (`--source-config`) hoặc **loại hẳn một file nguồn kém chất lượng** (`--exclude-sources`) sau khi xem báo cáo.
3. Công cụ tách giọng / lọc nhiễu bên ngoài chỉ là cấu hình tùy chọn (không tự tải/cài; báo rõ trạng thái `unavailable` khi thiếu):
   - Demucs: `https://github.com/facebookresearch/demucs`
   - DeepFilterNet: `https://github.com/Rikorose/DeepFilterNet`
   - SpeechBrain: `https://github.com/speechbrain/speechbrain`

---

## 3. Chống trùng lặp xuyên nguồn và chống rò rỉ tập kiểm tra

Ghi chú thực tế từ `Gop_y_V4.txt` chỉ rõ: **3 đoạn lời chào mở đầu giống nhau không được coi là 3 ví dụ độc lập**, và các câu trùng / cùng cảnh không được xuất hiện đồng thời ở `train` và `validation`/`heldout`.

Các lớp bảo vệ trong pipeline:
1. **Phát hiện trùng lặp xuyên nguồn:** kết hợp chuẩn hóa văn bản (`normalize_text_key`) và dấu vân tay âm học / SHA-256 (`acoustic_fingerprint`, `duplicate_group_id`).
2. **Chia tập theo khối nguồn 10 phút có vùng đệm bảo vệ 20 giây:** khối 8 mod 10 -> `validation`, khối 9 mod 10 -> `heldout`, các khối còn lại -> `train`; loại bỏ câu chạm mép 20 giây để hai câu kề nhau không tách sang hai tập khác nhau.
3. **Chống rò rỉ nghiêm ngặt:** các nhóm trùng (`duplicate_group_id`) hoặc cùng cảnh (`scene_group`) bị khóa để không thể đồng thời lọt vào cả `train` lẫn `validation`/`heldout`. Các clip chồng khoảng thời gian trong cùng nguồn sẽ chặn build cho tới khi người duyệt xử lý ranh giới.

---

## 4. Xác minh một người nói (Speaker Verification & Multi-Anchor)

- **Không giả định mọi giọng trong cả 3 file MP3 đều là cùng một người đọc** (có thể có thoại trích dẫn, đoạn khách mời, nhạc có lời hoặc đoạn chuyển cảnh).
- Sử dụng bộ trích speaker embedding 192 chiều (`speaker_encoder.onnx` đã có sẵn trong model).
- **Quy tắc Speaker Anchor bắt buộc:**
  - Chọn **nhiều clip neo (multi-anchor)** đã được **người duyệt chấp nhận** và **chỉ thuộc tập TRAIN**.
  - **Tuyệt đối không** dùng clip từ `validation` hoặc `heldout` để tạo speaker anchor.
- **Phân biệt đổi microphone / đổi cao độ với đổi người nói:**
  - Kết hợp điểm tương đồng speaker embedding (`speaker_similarity`), phân cụm speaker theo nguồn (`speaker_cluster_id`) và chẩn đoán microphone (phổ/âm lượng).
  - **Tuyệt đối không loại clip chỉ vì khác cao độ (pitch):** cùng một người kể khi hào hứng, ngạc nhiên hoặc hạ giọng kể chậm có thể lệch nhiều bán âm.
  - Mọi clip có độ tương đồng thấp hoặc nghi ngờ đều chỉ gắn cờ `speaker_uncertain` / `speaker_outlier_investigate` để **người duyệt nghe lại kèm ngữ cảnh nguồn**.

---

## 5. Cao độ, ngữ điệu, nhấn mạnh và nhãn gợi ý (`pitch.py`)

Pipeline phân tích và phân biệt rõ **8 hiện tượng riêng biệt** (không đánh đồng thành một lỗi):
1. Cao độ tự nhiên của người nói (natural speaker pitch)
2. Biến thiên nhấn mạnh cảm xúc (emphasis variation)
3. Ngữ điệu câu tiếng Việt (câu hỏi, cảm thán, kể chuyện)
4. Thanh điệu từ vựng tiếng Việt (lexical tone — ví dụ hỏi/huyền như "ủa" vs "ùa")
5. Khác biệt phổ/mức tín hiệu giữa các microphone
6. Thay đổi âm lượng đột ngột trong câu
7. Sai số đo F0 / vùng không hữu thanh (`pitch_uncertain`)
8. Trôi tông của model khi suy luận dài (`mark_pitch_drift` — chỉ cảnh báo, không sửa waveform).

**Quy tắc bảo toàn biểu cảm:**
- **Không bao giờ ép phẳng cao độ** mọi clip về một tông trung bình.
- Hệ thống gắn các nhãn gợi ý: `normal`, `low`, `high`, `rise`, `fall`, `fast`, `slow`, `question`, `exclamation`, `dialogue`, `narration`, `emphasis`, `english`, `foreign_name`, `pitch_uncertain`, `speaker_uncertain`.
- Mọi nhãn suy luận tự động đều được đánh dấu rõ ràng `tags_require_review: true` — chỉ là **gợi ý cho người duyệt và thống kê phân bố**, không phải nhãn đã xác nhận.
- Khi bật sampler cân bằng cho tập train (`--sampler-mode balanced`), trọng số luôn bị giới hạn (`--max-sample-repeat 3`), không phóng đại các clip `pitch_uncertain`/`speaker_uncertain`, và **không bao giờ chạm vào tập validation hoặc heldout**.

---

## 6. Quy trình từ điển phát âm tiếng Anh & tên riêng (`pronunciation_dict.json`)

Để khắc phục các lỗi đã ghi nhận trong `Gop_y_V4.txt` (ví dụ `Al` bị đọc nhầm thành `An` hoặc `AI`, `Mizelda` mất âm giữa, `r` bị đổi cứng thành `gi`), pipeline văn bản dùng đúng **4 bước đồng nhất giữa prepare/train và inference**:

```text
display_text  -->  spoken_text  -->  normalized_text  -->  phonemes (phones_for_text)
```

- **`display_text`**: giữ nguyên chính tả gốc dùng cho phụ đề và hiển thị (ví dụ `Re:Zero`, `Light Novel`, `Anime Wiki`, `Series`, `Mushoku Tensei`, `Subaru`, `Emilia`, `Rem`, `Roswaal`, `Vollachia`, `Priscilla`, `Arakiya`, `Al`, `Abel`, `Jamal`, `Mizelda`, `Cecilus`).
- **Từ điển ngoài mã nguồn (`VieNeu-TTS/finetune/4promax/pronunciation_dict.json`)**:
  - Khớp theo **cụm dài nhất trước (longest-match-first)** và **ranh giới từ chặt chẽ** (không bao giờ thay chuỗi con nằm bên trong từ khác!).
  - Mọi mục mặc định mới đều mang trạng thái `approved: false` (`status: "candidate_needs_review"`). **Không tự coi các thử nghiệm phiên âm trước đó là chuẩn đã duyệt.**
  - Quy tắc riêng cho **`Al`**: **tuyệt đối không** đổi `Al` thành `AI`, `ây ai` hay `An`; cung cấp bảng so sánh ứng viên (`Al`, `A-l`, `A ru`) để người nghe chốt theo đúng giọng mục tiêu. Không suy đoán mọi từ tiếng Anh theo kiểu phiên âm Nhật, và không tự động biến mọi chữ `r` thành `gi`.
  - **Dấu vân tay SHA-256 (`pronunciation_dict_fingerprint`)**: được ghi vào `release.json` và checkpoint train. Nếu bạn sửa từ điển phát âm sau khi build dataset, `train.py` (cả train mới và `--resume`) sẽ từ chối chạy với thông báo rõ ràng để buộc build lại dataset nhất quán.
  - Trước khi sinh âm thanh ở inference, `phones_for_text` luôn được ghi log lại để bạn biết ngay lỗi phát âm xuất phát từ đầu vào G2P hay từ model acoustic.

---

## 7. Luật duyệt dữ liệu thủ công (Human Review Rules)

Khi duyệt bằng `colab_review.py` (trong Colab) hoặc `ui.py` (local `127.0.0.1`):
1. **Nghe cả clip lẫn ngữ cảnh trước/sau ±3 giây** từ file gốc để chắc chắn câu không bị cắt cụt âm đầu/cuối và đúng cùng người kể.
2. **Chỉ bấm Chấp nhận (Approve)** khi cả 4 điều kiện đều đúng:
   - `transcript_ok`: đúng từng từ và dấu câu (`.`, `?`, `!`, `,`, `…`) khớp với âm thanh thực tế.
   - `speaker_ok`: đúng người nói mục tiêu (không lẫn giọng khác hay thoại lồng).
   - `audio_ok`: âm thanh đủ sạch, không clipping nặng, không nhạc nền át lời nói, không vang quá mức.
   - `boundary_ok`: ranh giới câu/ý tự nhiên, còn khoảng thở nhẹ, không cắt ngang âm tiết.
3. **Bắt buộc ghi rõ tên người duyệt và ghi chú điều tra** (nhất là với clip có cảnh báo `speaker_uncertain`, `listen_pitch_jump`, `check_music_noise_or_continuous_speech`, `english`, `foreign_name`).
4. **Dùng Skip hoặc Suggest Recut khi còn phân vân:**
   - `Skip`: để lại xem sau (không bao giờ lọt vào tập train).
   - `Suggest Recut`: đề xuất `start`/`end` mới (1–20 giây); nếu tạo clip mới thì clip cũ chuyển thành `superseded` và clip mới ở trạng thái `pending` — **phải nghe duyệt lại từ đầu**.
5. **Không có tự duyệt hàng loạt (no auto-batch-approve):** mọi nỗ lực gọi duyệt hàng loạt đều bị mã nguồn chặn cứng bằng `PermissionError`.
6. **Không chỉnh sửa trực tiếp sau khi đóng `release.json`:** khi cần sửa thêm dữ liệu sau này, hãy tạo `DATA_VERSION` mới để đảm bảo truy vết và tái lập.
