# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm **VuiChoi** · **Nguyễn Lâm Hoàng** · MSSV **2A202603448** · Ngày đo **08/12/2026**

Nhóm **VuiChoi** . **Vũ Xuân Trường** · MSSV **2A202603433** · Ngày đo **08/12/2026**

Máy **Windows 10 x86-64 (build 19045), Intel Core i5-1135G7, 8 GiB RAM, NVIDIA GeForce MX330 2 GiB VRAM**. Các phép đo dùng bản CPU của **llama.cpp b12977** (commit `1579b0254`) với Python 3.12.10. Server chọn 4 luồng CPU mặc định.

Model **Qwen3-0.6B**, tier thử nhanh của đề. Hai bản Q4_K_M và Q8_0 được quantize từ cùng tệp BF16. Máy có 8 GiB RAM và repo không kèm logits gốc 8B, nên dùng tier này để tự tính logits 16-bit và kiểm tra cả hai cửa chất lượng.

## Khuyến nghị

Tạm giữ **llama.cpp CPU + Qwen3-0.6B-Q8_0 + 1 slot**, với khối system và tool cố định ở đầu prompt, để thử nghiệm nội bộ. Q8_0 qua gate và giải mã nhanh hơn BF16. Ở mức 0,08 req/s, 1 slot có TTFT p95 **31,36 giây**, ITL p50 **240 ms** và hoàn tất **0,048 req/s**. Hoãn triển khai dưới SLO này vì cả ba cấu hình đều chưa có knee và goodput đạt SLO bằng **0 req/s** ở mọi mức đã đo.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf, qua gate | `results/quant.json` |
| Số slot (-np) | 1 cho thử nghiệm nội bộ | `results/sweep.json` |
| Knee dưới SLO (req/s) | Chưa thấy ở cả 1, 2 và 4 slot | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

KV F16 cần `2 × số lớp × số KV head × head_dim × 2 byte` cho mỗi token. Hệ số 2 đầu tiên tính cả K và V. Dung lượng tại một context bằng số byte mỗi token nhân số ô context, rồi chia cho 2²⁰ để đổi sang MiB.

| Config | Số lớp | KV head | Head dim | B/token F16 | MiB ở 4.096 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |

Đối chiếu với Qwen3-0.6B-Q4_K_M ở `-c 4096 -np 1 -v`, dùng dòng log có đủ 4.096 ô KV.

| Kiểu KV | Tính (MiB) | Server (MiB) | Độ lệch |
|---|---:|---:|---:|
| F16 | 448 | 448 | 0% |
| Q8_0 | 238 | 238 | 0% |

Với KV Q8_0, mỗi khối 32 phần tử dùng 32 byte dữ liệu và 2 byte lưu hệ số scale. Vì vậy, mỗi phần tử tốn trung bình 34/32 byte, giảm dung lượng KV **46,88%** so với F16 ở cùng context. Hai kiểu KV đều khớp công thức attention của Qwen3.

## 2 · Thứ tự prompt

Dự đoán ghi trước phép đo. A có TTFT trung vị thấp hơn và `cache_n` cao hơn B vì giữ khối tĩnh ở đầu. B với reuse 256 sẽ gần B với reuse 0 vì token giờ mới xuất hiện trước khối tĩnh.

Đo Qwen3-0.6B-Q4_K_M ở `-np 1`, context 8.192 và tối đa 8 token đầu ra. Mỗi biến thể có 1 lượt làm nóng và 20 lượt được tính.

| Biến thể | TTFT trung vị (ms) | Token tính lại (trung vị) | Token dùng lại (trung vị) |
|---|---:|---:|---:|
| A · reuse 0 | 2937 | 42 | 2990 |
| B · reuse 0 | 21766 | 3018 | 14 |
| B · reuse 256 | 22031 | 3018 | 14 |

A cần tính lại khoảng **1,4%** prompt và có TTFT thấp hơn B khoảng **7,4 lần**. Với B, token giờ thay đổi sớm cắt prefix chung sau 14 token. Cơ chế reuse của bản b12977 có thể bỏ qua một đoạn trong cache cũ khi prompt mới bỏ đoạn đó. Khi token giờ trong prompt mới đã đổi, cách dò này dừng ở chỗ lệch, nên reuse 256 giữ nguyên số token phải tính lại. Kết quả phù hợp với dự đoán.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Gate được lưu trước khi chạy. Yêu cầu mean KLD ≤ 0,05, top-1 trùng ≥ 90% và điểm tiếng Việt giảm ≤ 5 điểm phần trăm so với BF16. Mức giảm tối đa tương đương một câu trên tổng số 30 câu. Ngưỡng KLD và top-1 giới hạn mức thay đổi trong phân phối token. Cả ba bản dùng cùng dữ liệu KLD và cùng cấu hình 8 chunk × 512 token.

Các tốc độ là trung bình ± độ lệch chuẩn của 5 lần đo trên mỗi bản. Điểm tiếng Việt dùng cùng 30 câu, giải mã tham lam với `temperature=0`.

| Bản | GiB | Decode tg128 (tok/s) | Prefill pp512 (tok/s) | Mean KLD | Top-1 trùng | PPL / PPL gốc | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,369 | 37,1 ± 4,1 | 259,5 ± 5,7 | 0,060216 | 85,588% | 1,044056 | 17/30 (56,67%) | Trượt cửa 1 và 3 |
| Qwen3-0.6B-Q8_0 | 0,596 | 26,0 ± 0,4 | 135,2 ± 4,8 | 0,001330 | 97,598% | 0,999873 | 22/30 (73,33%) | Qua |
| Qwen3-0.6B-BF16 | 1,116 | 14,6 ± 0,1 | 129,4 ± 2,3 | 0 | 100% | 1 | 21/30 (70,00%) | Qua |

Q8_0 giải mã nhanh hơn BF16 khoảng **79%**, trong khi prefill nhích khoảng **4%**. Q4_K_M giải mã nhanh hơn Q8_0 khoảng **43%** và prefill nhanh hơn khoảng **92%** trong phép đo CPU này. Mức tăng prefill của Q4_K_M khác nhận định trong đề. Mỗi bản được chạy thành một cụm riêng nên kết quả mô tả đúng lượt đo này, còn ảnh hưởng của backend CPU, nhiệt độ và tải nền chưa được tách riêng.

Q4_K_M vượt ngưỡng KLD, tỷ lệ trùng top-1 thấp hơn ngưỡng và điểm tiếng Việt giảm **13,33 điểm phần trăm** so với BF16. Q8_0 qua cả hai cửa và hơn BF16 một câu trong bộ kiểm tra. Chênh lệch một câu trên 30 câu chưa đủ để kết luận Q8_0 có chất lượng tổng quát cao hơn BF16.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước phép đo là TTFT p95 ≤ 2 giây và ITL ≤ 100 ms. Dự đoán 2 slot có thể tăng goodput so với 1 slot. Mức 4 slot có thể tăng ITL do chia sẻ tài nguyên tính toán.

Sweep chạy Q8_0, prefix A dùng chung và KV F16. Mỗi slot có 4.096 ô context. Tất cả slot được làm nóng trước khi đo. Generator phát request theo nhịp Poisson open-loop, dùng cùng seed 22 và yêu cầu đúng 32 token đầu ra với `ignore_eos`. Thời hạn mỗi request là 45 giây.

Lượt thăm dò với một request trên server đang rảnh, sau khi làm nóng, có TTFT **5,48 giây**, thời gian toàn bộ **11,77 giây** và dùng lại **2.986 token**. Để giữ thời lượng, sweep chính dùng **8 request mỗi mức** tại **0,08 · 0,12 · 0,18 · 0,25 req/s** cho cả 1, 2 và 4 slot. Mức thấp nhất xấp xỉ tốc độ hoàn thành của một request chạy riêng. Ba mức còn lại tăng dần để quan sát hàng chờ và tác động của thêm slot.

TTFT p95 tính trên các request hoàn tất. Số trong ngoặc là request hoàn tất trên tổng 8 request. Dấu **—** biểu thị mức tải không có request hoàn tất.

| Tải đến (req/s) | TTFT p95 1 slot (s) | TTFT p95 2 slot (s) | TTFT p95 4 slot (s) |
|---:|---:|---:|---:|
| 0,08 | 31,36 (7/8) | 34,47 (8/8) | 34,93 (5/8) |
| 0,12 | 37,83 (8/8) | 29,64 (8/8) | — (0/8) |
| 0,18 | 34,39 (7/8) | 12,05 (3/8) | — (0/8) |
| 0,25 | 33,78 (5/8) | 17,27 (2/8) | 16,24 (4/8) |

| Slot | Knee (req/s) | ITL p50 ở 0,08 req/s | Tốc độ hoàn tất cao nhất (req/s) | Goodput cao nhất (req/s) |
|---:|---|---:|---:|---:|
| 1 | Chưa thấy | 240 ms | 0,078 | 0 |
| 2 | Chưa thấy | 440 ms | 0,079 | 0 |
| 4 | Chưa thấy | 434 ms | 0,052 | 0 |

Hai slot hoàn tất thêm một request ở tải nhẹ nhưng ITL p50 tăng từ 240 lên 440 ms. Tốc độ hoàn tất cao nhất của 1 và 2 slot gần nhau, còn 4 slot giảm xuống 0,052 req/s. Goodput tính số request hoàn tất trong cả hai ngưỡng TTFT và ITL trung bình của request trên mỗi giây. Kết quả **0 req/s** ở cả ba cấu hình bác bỏ dự đoán 2 slot sẽ tăng goodput.

TTFT p95 ở 2 slot giảm xuống 12,05 giây tại 0,18 req/s vì chỉ 3 request hoàn tất và 5 request timeout. Mức đó vẫn vượt SLO và hàng chờ tăng. Sau khi làm nóng, TTFT của request chạy riêng lần lượt là 4,49, 10,62 và 18,49 giây ở 1, 2 và 4 slot. Một slot có TTFT thấp nhất khi chạy riêng và ITL thấp nhất ở mức tải nhẹ nên phù hợp hơn cho thử nghiệm nội bộ trên máy này.

![Knee](../results/sweep.svg)

## Giới hạn

- Kết quả áp dụng cho Qwen3-0.6B trên CPU của laptop này. Thời gian prefill, bộ nhớ và số slot thích hợp có thể thay đổi với Qwen3-8B hoặc backend GPU.
- KLD dùng 8 chunk văn bản tổng hợp LogiX. Bộ tiếng Việt có 30 câu, mỗi câu chiếm 3,33 điểm phần trăm. Gate chưa bao phủ chất lượng ở context dài.
- Sweep làm nóng prefix chung trước khi đo và yêu cầu model sinh đủ số token đã định. Tải dùng prefix riêng, cache lạnh hoặc câu trả lời dài hơn có thể có TTFT và knee khác.
- Mỗi mức tải chỉ phát 8 request với một seed. Theo cách tính nearest-rank, p95 bằng TTFT lớn nhất trong các request thành công của mức đó. Báo cáo xét cả lỗi và timeout khi đọc kết quả.

## Lệnh tái lập

Chạy từ gốc repo trong PowerShell với bản CPU của llama.cpp b12977. Giữ các ngưỡng trong `submission/gate.json` trước khi chạy phần quant.

```powershell
$env:LLAMA_BIN_DIR = (Resolve-Path models/llama-b12977).Path
$env:PYTHONUTF8 = '1'
python tools/get_models.py --tier smoke
python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0
python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-BF16.gguf --base-model models/Qwen3-0.6B-BF16.gguf --ctx 512 --chunks 8 --repeats 5
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --turns 20
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --rates 0.08 0.12 0.18 0.25 --n 8 --slo-ttft 2 --slo-itl 0.1 --timeout 45
python verify.py
```
