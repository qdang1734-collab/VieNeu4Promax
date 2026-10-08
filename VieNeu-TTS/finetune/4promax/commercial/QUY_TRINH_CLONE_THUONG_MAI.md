# Quy trình clone giọng thương mại có giám sát

Phiên bản thiết kế 1.0, ngày 08/10/2026. Phạm vi: quy trình backend,
hợp đồng dữ liệu, kiểm định và dự báo thời gian; chưa xây web, chưa triển
khai dịch vụ nhiều khách hàng hoặc tự train trên file upload.

## 1. Định nghĩa sản phẩm

Khách gửi một hay nhiều bản thu, tổng tối thiểu 30 phút sau kiểm tra file
trùng; hệ thống chuẩn bị dữ liệu và fine-tune adapter riêng cho đúng một
người nói. Đầu ra là model đã kiểm định có thể đọc nội dung mới theo
chất giọng người đó, không chỉ speaker embedding hay zero-shot reference.

Không cam kết giống y hệt 100%, đúng mọi tên riêng hay tái hiện mọi cảm xúc.
30 phút đầu vào không tương đương 30 phút dữ liệu đủ chuẩn. Có thể cần thu
bổ sung nếu thiếu lời sạch, ngữ cảnh phát âm hoặc cảm xúc khách mong muốn.

Mỗi khách có tenant_id; mỗi đơn có job_id; mỗi giọng có voice_id và consent_id.
Một adapter chỉ thuộc một người nói. Khởi tạo từ VieNeu nền được khóa
revision, tuyệt đối không từ model giọng cá nhân 4Promax hoặc khách trước.
Train nối chỉ khi cùng khách, cùng người nói, đủ quyền và kiểm tra parent.

## 2. Tiếp nhận, quyền sử dụng và bảo mật

1. Thu xác nhận quyền sở hữu/được ủy quyền sử dụng giọng và nội dung bản thu;
   phạm vi sử dụng thương mại, thời hạn, quyền xóa và điều kiện phát hành.
2. Có bước kiểm chứng chủ giọng phù hợp, ví dụ đọc câu thử trực tiếp và
   đối chiếu người nói; không coi checkbox hoặc similarity là chứng cứ đủ.
3. Không xử lý mạo danh, lừa đảo hoặc nội dung vượt phạm vi được đồng ý.
4. File upload vào kho private/quarantine, không public URL hoặc đưa vào Git.
5. Kiểm tra chữ ký định dạng, decode thật, lỗi/truncated, giới hạn byte/thời
   lượng, số file, hash trùng và giới hạn tài nguyên decoder.
6. Decode sandbox với timeout; không thực thi tên file/metadata bằng shell.
7. Mã hóa lưu trữ, phân quyền theo tenant, link tải có thời hạn, audit truy cập.
8. Chính sách giữ/xóa audio, transcript, embedding, adapter và backup có thời
   hạn rõ ràng. Không tự dùng dữ liệu khách để cải thiện model chung.

Phải kiểm tra giấy phép của đúng revision VieNeu, codec, ASR, denoiser,
diarization và trọng số liên quan trước khi kinh doanh. Model card VieNeu
hiện ghi Apache-2.0; điều đó không thay quyền sử dụng giọng/nội dung khách.
Giữ license/NOTICE và log revision; cần rà soát pháp lý phù hợp nơi cung cấp.

## 3. Kiểm kê và báo cáo sơ bộ

Lưu original immutable, SHA-256, tên hiển thị được làm sạch, sample rate,
channels, duration, lỗi decode. Không tính lại file trùng là giờ thu mới.
Phân tích VAD và overlap, nhạc/nhiễu/vang, clipping, mức tín hiệu, im lặng.
Ghi raw_seconds, unique_seconds, speech_seconds và usable_seconds riêng.

Nhiều file có thể khác mic/sample rate/channels. Chọn kênh sạch có người
nói; không trộn stereo mù quáng vì có thể hủy pha. Không đổi pitch/tốc độ.
Đề xuất thu bổ sung ngay nếu lời nói ít, nhiều người, âm méo hoặc nhạc lớn.

## 4. Làm sạch trước khi clone

Đầu ra bắt buộc: file sạch riêng cho từng file nguồn, bản báo cáo chất lượng
và ánh xạ timeline. Giữ cả raw lẫn clean, không ghi đè original.

Pipeline đề xuất:
1. Decode thành PCM/lossless, giữ sample rate đủ cho engine xử lý.
2. Sửa DC offset/mức âm an toàn khi cần; không limiter mạnh gây méo giọng.
3. Audio đã sạch: passthrough vào clean version, không denoise bắt buộc.
4. Audio có nhiễu ổn định/nhẹ: thử denoiser đã khóa model/version, chẳng hạn
   DeepFilterNet, benchmark trước khi chọn làm mặc định.
5. Nhạc/tiếng người xen/vang nặng: phân luồng đặc biệt hoặc yêu cầu thu lại;
   không coi bộ khử nhiễu thường là giải pháp đảm bảo tách sạch mọi thứ.
6. Xử lý file dài theo cửa sổ có context/overlap; bù latency của bộ lọc,
   kiểm tra seams. Không xóa im lặng hoặc thời gian nếu chưa ghi mapping.
7. Xuất clean/<source_id>.flac, hash, sample rate/channels, cấu hình denoise,
   timeline map và trạng thái chất lượng. Resample bản phụ đúng yêu cầu ASR
   hoặc codec, không liên tục resample qua nhiều lần.

Kiểm định trước/sau:
- Chọn mẫu đầu/giữa/cuối, đoạn phụ âm yếu, tên riêng, cảm thán và âm cuối.
- Đối chiếu clipping, speech retention, chênh transcript ASR, speaker và
  cảm nhận âm sắc; các metric chỉ gắn cờ, không tự chứng minh chất lượng.
- Nếu mất âm cuối, kim loại, bơm âm lượng hoặc biến chất giọng, giảm mức
  lọc/chọn raw sạch hơn hoặc chặn job. Không train bằng clean chưa đạt.
- Nếu rút chỉ lời nói thành file sạch tổng, kèm bảng ánh xạ từng đoạn về
  nguồn; không dùng phép nối này thay thế split theo thời gian nguồn.

## 5. Xác định đúng một người nói

VAD + diarization + embedding để gắn cờ nhiều người, overlap hoặc khác mic.
Người dùng chọn/xác nhận người mục tiêu; reviewer nghe nhóm nghi ngờ.
Embedding phải đo trên raw/clean khi cần để điều tra ảnh hưởng bộ lọc.
Không tự loại tất cả outlier hoặc tự gộp nhiều speaker vào một giọng.
Lời người khác/overlap không được đưa vào adapter mục tiêu.

## 6. Transcript và cắt clip tự nhiên

1. ASR có word timestamps trên clean, có context từ bản nguồn.
2. Nhận glossary khách cung cấp: tên người, tiếng Anh, cách viết, cách đọc.
   Glossary hỗ trợ nhận dạng, không tự thêm nội dung không có trong audio.
3. Cắt tại ranh giới câu/ý và khoảng lặng phù hợp; clip 1-20 giây, ưu tiên
   ngắn hơn nếu đủ ý. Khoảng giữa âm tiết không là ranh giới hợp lệ.
4. ASR lại từng clip; so với context, text/audio, độ dài, cạnh đầu/cuối.
5. Hàng đợi reviewer sửa transcript, dấu câu, câu bị cắt, tên riêng và
   cảm thán/nói ngập ngừng. Lưu text trước/sau, người duyệt, lý do và hash.
6. Transcript ghi đúng lời thực sự được nói; không phiên âm tiếng Anh tùy
   tiện, không bịa "Aaaa/eeee" hoặc nhãn cảm xúc chỉ từ đoán ASR.

Gói thương mại chất lượng cao: toàn bộ transcript TRAIN cần được nghe
duyệt; tự động chỉ là sàng lọc. Nếu bán gói automatic_approximate, phải
nêu rõ giới hạn, có quyền yêu cầu sửa và không quảng cáo đã xác minh hết.
Clip vi phạm cứng bị chặn; bất đồng không giải quyết bằng ép threshold.

## 7. Dataset, split và giữ chất giọng

Manifest từng clip gồm source_id, khoảng raw và clean, duration, audio hash,
text, glossary revision, speaker decision, QA flags, reviewer và split.
Tách theo phiên/khối nguồn và vùng bảo vệ, loại trùng text/audio giữa tập;
không random từng clip liền nhau. Khi dữ liệu nhỏ, vẫn cần các tập kiểm
tra đủ lời/cảm xúc; thiếu dữ liệu thì yêu cầu thêm chứ không bỏ validation.

Thiết kế ban đầu: train/validation/held-out theo khối khoảng 80/10/10,
vùng bảo vệ 20 giây, tùy nguồn điều chỉnh có ghi quyết định.
Validation dùng chọn checkpoint; held-out chỉ kiểm tra cuối, không chọn best.

Kiểm tra usable speech sau split và coverage. Chính sách đề xuất: dưới
30 phút lời đủ chuẩn cần người phụ trách duyệt hoặc yêu cầu thêm; không
hứa nhận 30 phút audio bất kỳ là sẽ có model chất lượng cao tự động.

Cân bằng phiên mic/độ lớn, câu bình thường, tên/Anh-Việt, cảm thán.
Lấy cả câu có tên và ngữ cảnh trước/sau để học nhịp chuyển tiếng tự nhiên.
Không chỉ train tên riêng đứng một mình. Replay cảm xúc chỉ trên TRAIN,
có trần và kiểm validation để tránh mọi câu đều biến thành diễn cảm.
Giữ speaker anchor TRAIN cố định. Không dùng clip validation làm reference.

## 8. Huấn luyện thực sự và lựa chọn cấu hình

Freeze dataset release với hash; dùng codec MOSS đúng VieNeu để chuẩn bị
codes. MOSS không thay thế TTS. Khóa tokenizer, phonemizer, base revision.

Trên 4060 Ti 16 GB: cấu hình dự án hiện có là điểm bắt đầu đo, không áp
dụng cứng cho mọi khách: LoRA rank 32 all/acoustic, batch 1, grad accumulation
8, gradient checkpointing. Pilot VRAM và sequence length trước full run.
So sánh rank/target/LR theo validation và nghe, không mặc định tăng rank tốt.
Số epoch/steps có trần, early-stop và tối thiểu đánh giá hợp lý theo dữ liệu.

Lưu train/audio/text loss, codebook accuracy, validation loss, GPU peak,
optimizer steps, số frame xử lý, thời gian, seed và phiên bản phần mềm.
Checkpoint có optimizer/scheduler/RNG để resume đúng cùng dataset.
Train nối dataset mới dùng adapter cha cùng giọng và lịch tối ưu mới,
không gọi đó là resume nguyên checkpoint nếu optimizer đã reset.

Best adapter theo validation, không theo train loss thấp nhất. Giữ bản cha,
không overwrite. Nếu không có trained best đạt cổng, không phát hành.

## 9. Kiểm thử phát âm, chất giọng và đọc dài

Bộ kiểm thử có câu mới không trong train, tên/glossary, code switching,
số, dấu câu, lời dài, cảm thán và các lỗi được khách báo.
Tạo A/B ẩn danh với reference thật và baseline, cùng text/seed/cấu hình.

Theo dõi riêng:
- Giống người nói và đúng âm sắc.
- Độ rõ/phát âm/tên riêng và nhịp chuyển tiếng.
- Hụt âm cuối, lặp, thêm tiếng, im lặng và thứ tự chunk.
- Pitch drift giữa chunk; so với độ biến thiên người thật.
- Cảm xúc/độ ngân đúng ngữ cảnh, không chỉ chậm toàn bài.

ASR và speaker score chỉ cảnh báo; không tự chấm "giống 100%".
Chỉ công bố SLA chất lượng sau benchmark trên nhiều giọng và khách nghe
duyệt. Nếu chưa đạt: sửa dữ liệu/glossary, thu thêm, train lại có giới hạn.

Inference dài chia theo câu/ý, speaker anchor nhất quán, giới hạn frame,
sampling ổn định và xử lý mép không xóa âm đang nói. Không cam kết một
seed loại hết mọi đổi tông. Khách có thể chọn giọng kể đều hoặc cảm xúc,
nhưng không dùng pitch/time-stretch che lỗi train rồi gọi là model đã học.

## 10. Merge, bàn giao và rollback

Merge adapter vào bản model mới có version, chạy smoke inference thật,
kiểm tra held-out và nghe duyệt. Bàn giao model/adapter, config, provenance,
glossary, bộ test, clean audio được phép trả và quality report.

Tách trạng thái MODEL_READY_FOR_REVIEW và CUSTOMER_ACCEPTED. Train xong
không có nghĩa đã hoàn tất full đơn hàng nếu còn cổng nghe/chấp thuận.
Đổi active version atomically, giữ bản trước theo thời hạn, có rollback.
Trọng số/audio khách nằm private per-tenant, không tự push lên GitHub này.
GitHub chỉ đồng bộ mã/quy trình và các artifact chủ dự án đã cho phép.

## 11. Thời gian hoàn tất: mô hình dự báo thực tế

Không tính ETA chỉ từ "30 phút" hoặc "8 giờ". Cần unique/raw speech,
clean usable audio, số clip/frame, quality/review backlog, GPU và hàng đợi.

Sau upload: báo dự báo sơ bộ và các giả định, chưa chốt chất lượng.
Sau mẫu kiểm định: cập nhật dựa trên tỷ lệ giữ lại và mức cần sửa.
Sau encode/pilot train: dùng frame throughput/optimizer-step timing thật.
Trong job: cập nhật range và phần còn lại theo tiến độ, không chạy lại
công thức tổng khi đã làm xong các stage. Tách thời gian upload khỏi xử lý.

Công thức serial một worker/GPU:
T_machine = T_queue + T_decode + T_clean + T_context_ASR + T_clip_ASR
          + T_QA + T_encode + T_train + T_validation + T_merge_eval_pack.
T_order = T_machine + T_human_review + T_customer_response + T_rework.

RTF = wall-clock processing seconds / audio seconds, không phải hệ số
giống giọng. Với stage xử lý toàn nguồn dùng unique_seconds; xử lý clip
dùng approved_seconds; đừng dùng input thô cho mọi stage.
T_train = planned optimizer_steps * measured seconds/optimizer_step,
validation time riêng nếu timing train không gồm nó. Kế hoạch steps cần
frame bucket/clip thực, replay và grad accumulation, không lấy giờ tùy ý.

Benchmark mẫu đại diện 5-10 phút có nhiễu/cảm xúc/tên, đo cold start,
model load và tốc độ trên worker có cùng phiên bản/profile. Dùng range
quan sát thấp/cao hoặc percentile lịch sử đã hiệu chỉnh, không tự gọi
range là P90 nếu chưa có dữ liệu. Tăng bất định khi source/GPU khác mẫu.

Nếu chưa biết thời gian nghe sửa hoặc phản hồi khách: chỉ báo machine ETA;
full-order ETA phải ghi "chưa xác định", không bịa giờ giao hàng.
Queue/review/rework là biến riêng. Chỉ song song các stage độc lập với đủ
tài nguyên; trên một GPU không cộng tốc độ ảo cho ASR và train cùng lúc.

estimate.py bên cạnh tài liệu tính range từ duration, steps và profile đo
được. Nó không tự đo tốc độ, không tự chạy clone và không dùng tốc độ
4060 Ti làm mặc định cho GPU bất kỳ. profile.example.json chỉ là ví dụ
đơn vị/cách nhập, calibrated=false nên bị chặn để tránh dùng làm lời hứa.

## 12. Hợp đồng job và vận hành

Trạng thái:
UPLOADED -> RIGHTS_PENDING -> AUDITING -> CLEANING -> CLEAN_REVIEW
-> TRANSCRIBING -> TRANSCRIPT_REVIEW -> DATASET_FROZEN -> ENCODING
-> TRAINING -> VALIDATING -> MERGING -> EVALUATING
-> MODEL_READY_FOR_REVIEW -> CUSTOMER_ACCEPTED -> DELIVERED.

Nhánh: NEEDS_MORE_AUDIO, NEEDS_SPEAKER_CONFIRMATION, NEEDS_REPAIR,
FAILED_RETRYABLE, FAILED_FINAL, CANCELLED, DELETION_REQUESTED.
Các tên là state contract đề xuất, chưa phải worker service đã triển khai.

Mỗi stage idempotent theo hash input/config, có timeout, retry có trần,
checkpoint và audit. Thay clean/transcript làm invalid cache phụ thuộc.
Stage cần quyền hoặc người duyệt phải chờ, không tự skip để giao nhanh.
Per-tenant ACL cả queue/storage/inference; một GPU chỉ có số slot đã đo.
Hủy job giữ trạng thái nhất quán, không xóa model đã giao trước theo ý máy.

Lưu progress theo phần việc (files/seconds/clips/steps), stage ETA và blocker.
Không dùng phần trăm steps training làm phần trăm toàn đơn.

## 13. Lộ trình triển khai, chưa làm web

Giai đoạn A: thống nhất chính sách chất lượng/quyền/retention, inventory
dependencies/license và chuẩn job manifest; tạo test voices có ủy quyền.
Giai đoạn B: backend CLI xử lý nhiều file, kho riêng, denoise QA/timeline,
diarization flags và hàng đợi nghe sửa; kiểm chứng clean audio thật.
Giai đoạn C: tổng quát hóa pipeline hiện có sang per-job paths, bỏ giả định
giọng chủ dự án; fixed split, training/merge/evaluation adapters riêng.
Giai đoạn D: benchmark end-to-end 30 phút, 1/3/8 giờ trên GPU mục tiêu,
đo ETA sai số và chất lượng; thêm retry/resume/rollback và xóa tenant.
Giai đoạn E: thử nghiệm khách được ủy quyền, duyệt nghe và ổn định SLA.
Sau đó mới xây web/API thanh toán và hạ tầng scale. Chưa mở auto-training
public chỉ vì đã có tài liệu này hoặc demo một giọng đạt kết quả tốt.

## Nguồn kỹ thuật đã kiểm tra

- VieNeu model card và giấy phép: https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo
- Denoiser ứng viên, chưa tích hợp: https://github.com/Rikorose/DeepFilterNet
- Mã pipeline hiện có: ../README.md và các module prepare/train/package/inference.
