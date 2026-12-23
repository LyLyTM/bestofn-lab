# bestofn-lab — Best-of-N dưới reward lệch: điểm ngoặt ở đâu, và pooling nào không phải hy sinh?

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Misra, Ananthakrishnan & Jagadeesan, *Nonmonotone Scaling of Best-of-N under
Reward Misalignment* (arXiv:2612.37479, nộp 22/12/2026). **Chỉ abstract được
đọc**: đây là mô hình rời rạc thu nhỏ, tường minh của lab — không tái lập định
nghĩa tail alignment hình thức, chứng minh, hay thực nghiệm LLM judge (hai điểm
ngoặt) của tác giả. Mọi con số trong README đều do benchmark của repo này tính ra.

## Mô hình lab

- Ứng viên rơi vào bin proxy `i` (xếp tăng dần theo điểm proxy) với xác suất
  `p[i]`, và có kỳ vọng true reward `r[i]` trong bin đó. Best-of-N rút `N` ứng
  viên iid, giữ một ứng viên ở bin proxy cao nhất, hòa thì chọn đều ngẫu nhiên.
  Kỳ vọng đúng tuyệt đối: `E[N] = Σ r[k]·(F[k]^N − F[k−1]^N)` với `F` là CDF.
- Đẳng thức trung tâm của lab:
  `E[N+1] − E[N] = Σ_k (r[k+1] − r[k]) · F[k]^N · (1 − F[k])`.
  Hướng của đường cong tại ngân sách `N` là tổng có trọng số của các **local
  alignment** `r[k+1] − r[k]`; trọng số dồn dần về các ngưỡng cao khi `N` tăng.
  Dấu của hiệu được tính exact bằng số nguyên (lũy thừa lặp), nên kiểm được
  điểm ngoặt tới `N` hàng nghìn mà `Fraction` trực tiếp sẽ phình.
- **Pooling** (coarsening): chia bin thành các khoảng liên tiếp, chọn đều trong
  khoảng cao nhất có mặt; mỗi khoảng hành xử như một bin có khối lượng tổng và
  reward là trung bình có trọng số khối lượng. Pooling **PAVA** (pool adjacent
  violators, hồi quy isotonic có trọng số) cho dãy reward khoảng không giảm.
  Oracle liệt kê **mọi** cách chia khoảng để đối chiếu.

## Phát hiện chính (số exact từ `benchmarks/bench.py`, 8 bảng, ~18 giây)

1. **Đuôi dao động tạo điểm ngoặt ở ngân sách cấp số nhân.** `p = (1/2, 2/5,
   9/100, 9/1000, 1/1000)`, `r = (0, 10, 0, 10, 0)`: đường cong lên đỉnh 6,307
   tại `N=3`, xuống đáy 2,689 tại `N=26`, lên đỉnh 6,977 tại `N=255`, rồi sụp
   về 0 (tại `N=4000` còn 0,183). Ba điểm ngoặt, dấu hiệu `+ − + −` đúng bằng
   dấu local alignment. Best-of-N "nhìn" vào quantile ngày càng sâu; mỗi lớp
   đuôi hiếm hơn một bậc độ lớn đóng góp một điểm ngoặt ở ngân sách lớn hơn
   một bậc độ lớn — đánh giá tới `N=16` hay `N=64` đều kết luận sai hướng cuối.
2. **Số điểm ngoặt bị chặn bởi số lần đổi dấu local alignment — nhưng bound
   lỏng, và định nghĩa tail ngây thơ thì sai.** Census 300 phân phối ngẫu nhiên
   (4–7 bin): 152 ca 0 điểm ngoặt, 118 ca 1, 30 ca 2 (tới `N=256`). Bound local
   alignment vi phạm **0/300**, nhưng chỉ chặt ở 66/300, slack trung bình 1,60.
   Định nghĩa tail alignment ngây thơ của lab, `E[r|trên ngưỡng] − E[r|dưới
   ngưỡng]`, cho bound chặt hơn trên giấy (slack 0,32) nhưng **vi phạm 40/300**
   — nó không phải đối tượng đúng trong mô hình rời rạc này (định nghĩa của tác
   giả trong toàn văn có thể khác; lab không khẳng định gì về nó).
3. **PAVA pooling đơn điệu và trội hơn best-of-N thô ở mọi ngân sách.** Census
   200 phân phối, `N ≤ 128`: đường pooled không đơn điệu 0/200, nằm dưới đường
   thô tại một `N` nào đó 0/200, `E[1]` bằng nhau 200/200, tốt hơn hẳn ở đâu đó
   198/200. Gain trung bình pooled−thô: 0,56 tại `N=2`, 0,97 tại `N=4`, 1,35
   tại `N=16`, bão hòa 1,44 tại `N=128` (giới hạn là reward khối đỉnh pooled
   trừ reward bin đỉnh thô). Pooling đúng cách không tốn gì ở ngân sách nhỏ mà
   mua bảo hiểm ở ngân sách lớn.
4. **Một pooling duy nhất tối ưu cho mọi ngân sách cùng lúc (trong census).**
   Oracle liệt kê mọi cách chia khoảng, 80 phân phối 5–6 bin × 14 ngân sách
   `N=1..128`: số cặp (cách chia, ngân sách) mà một pooling khác thắng PAVA là
   **0**; pooling tốt nhất riêng cho từng ngân sách cũng chỉ bằng PAVA (gap tối
   đa đúng 0). Không cần chọn khoảng theo ngân sách — ít nhất trong lớp pooling
   khoảng của mô hình này, khẳng định "một lựa chọn khoảng tối ưu mọi `N`" của
   abstract tái hiện được ở quy mô thu nhỏ.
5. **Pooling ngây thơ thì hy sinh thật.** Cùng kiểu census 200 phân phối,
   `N ≤ 64`: pool cặp cố định nằm dưới đường thô ở đâu đó trong 132/200 ca
   (vẫn không đơn điệu 132/200, mất tối đa 5,99); pool độ rộng 3: 122/200, mất
   tối đa 6,23; pool nửa trên: 98/200, mất tối đa 8,06; pool tất cả thành một:
   đơn điệu (phẳng) nhưng dưới đường thô 118/200. Gain trung bình tại `N=16`
   của các scheme ngây thơ chỉ +0,03…+0,19 so +1,53 của PAVA. "Coarsening" tự
   nó không cứu được gì; khoảng phải đặt đúng chỗ alignment âm.
6. **Đổi dấu ≠ đáng kể: biên độ và độ trễ quyết định.** Thu nhỏ biên độ dao
   động họ ở mục 1 (`r = 5 ± a`): điểm ngoặt giữ nguyên 3/26/255 với mọi `a`,
   swing co đúng tỉ lệ `a` (a=0,01: swing lớn nhất 0,0136) — đếm điểm ngoặt
   không nói gì về mức hại. Ngược lại có đổi dấu mà không có điểm ngoặt nào:
   `r = (0, 1, 0, 1, 1)` có 2 lần đổi dấu local alignment nhưng đường cong tăng
   đơn điệu. Và bin đỉnh xấu càng hiếm, sụp đổ càng muộn: `r = (0, 5, 10, 0)`,
   khối lượng bin đỉnh `δ = 10^-1 → 10^-4` thì đỉnh đường cong dời `N=4 → 11 →
   21 → 31` (khoảng +10 mỗi bậc độ lớn), `E[16]` *tăng* 1,71 → 9,84 trong khi
   giới hạn `N→∞` vẫn là 0 — đánh giá ngân sách cố định càng dễ bị lừa khi
   đuôi xấu càng hiếm.
7. **Pooling theo reward ước lượng: nhiễu nhỏ chịu được, nhiễu lớn vỡ.** PAVA
   chạy trên `r̂ = r + nhiễu` rồi áp lên `r` thật (150 phân phối): thang nhiễu
   0,25 → đường pooled không đơn điệu 1/150, dưới đường thô 1/150; thang 1 →
   10/150 và 4/150; thang 2 → 13/150 và 13/150, đồng thời dưới PAVA thật ở
   đâu đó trong 53/150 ca. Bảo đảm "không hy sinh" là bảo đảm theo `r` dùng để
   pool; ước lượng `r` từ dữ liệu hữu hạn làm nó thành xác suất, không còn
   tuyệt đối.
8. **Ngân sách tối ưu hữu hạn là chuyện thường, và hòa trong bin có thể tự tạo
   reward hacking.** Census 200 phân phối: bin đỉnh không phải bin tốt nhất ở
   155/200 ca; ngân sách tối ưu (≤512) là `N=1` ở 67 ca, 2–8 ở 47, 9–64 ở 8,
   65–512 ở 78. Dùng `N=4096` thay vì ngân sách tốt nhất ≤512: regret trung vị
   0,49, vượt 0,5 ở 98/200 ca, tối đa 6,85; chỉ 64/200 ca còn đang cải thiện.
   Riêng hòa trong bin: proxy đã aligned ở mức trung bình bin (`r = 0, 5, 10`)
   nhưng trong bin đỉnh true reward là 4 hoặc 16 — chọn hòa ngẫu nhiên cho
   giới hạn 10, chọn hòa theo tín hiệu phụ hackable (luôn vớ phải ứng viên tệ
   trong bin đỉnh khi có mặt) tạo điểm ngoặt tại `N=6` và giới hạn 4, chọn hòa
   oracle cho giới hạn 16. Alignment ở độ phân giải bin không bảo vệ được độ
   phân giải mịn hơn bên trong bin.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 8 bảng, ~18 giây
```

## Giới hạn

Bin rời rạc hữu hạn, ứng viên iid, `r[i]` là kỳ vọng trong bin (phân tán trong
bin chỉ xét ở bảng 8), hòa chọn đều trừ khi nêu khác, `r` biết chính xác trừ
bảng 7. Census là phân phối ngẫu nhiên seed cố định, không phải chứng minh;
bound mục 2 và tính tối ưu mục 4 là quan sát census trong mô hình này. Hướng
v0.2: đọc toàn văn đối chiếu định nghĩa tail alignment và lớp selection rule
của tác giả, proxy liên tục (quantile thật), ứng viên tương quan/không iid,
ước lượng `r` từ mẫu hữu hạn với khoảng tin cậy cho quyết định pool, selection
mềm (softmax/ε-greedy) thay best-of-N cứng.

## English summary

Exact small-model lab (stdlib Python, `Fraction` arithmetic) inspired by the
abstract of Misra, Ananthakrishnan & Jagadeesan (arXiv:2612.37479; abstract
only — the authors' formal tail-alignment definition, proofs, and LLM-judge
experiments are not reproduced). Candidates fall in ordered proxy bins with
masses `p[i]` and conditional true rewards `r[i]`; best-of-N keeps a candidate
from the top bin present. The lab's central identity writes
`E[N+1]-E[N]` as a weighted sum of local alignments `r[k+1]-r[k]` with weights
concentrating on higher thresholds as `N` grows, and pooling partitions bins
into intervals selected uniformly inside the top interval. Findings: an
oscillating tail produces three turning points at geometric budgets
(N=3, 26, 255); over a 300-instance census the turning-point count never
exceeds the sign changes of local alignment (0 violations, but tight in only
66/300), while a naive above/below-threshold tail alignment is not a valid
bound (40/300 violations); PAVA (isotonic) pooling is monotone and dominates
raw best-of-N at every budget (0/200 failures, mean gain 1.35 at N=16), and an
oracle over all interval poolings never beats it at any of 14 budgets —
one pooling is simultaneously optimal in this model; naive poolings fall below
raw best-of-N somewhere in 98–132/200 instances; sign changes say nothing
about significance (turning budgets are amplitude-invariant while swings scale
with amplitude, and a rarer bad top bin delays the collapse by ~10 budgets per
decade while raising E[16]); pooling from noisy reward estimates breaks the
no-sacrifice guarantee gradually (1/150 failures at noise 0.25, 13/150 at
noise 2); the optimal budget is often finite (regret of N=4096 exceeds 0.5 in
98/200 instances), and adversarial within-bin tie-breaking creates reward
hacking (turning point at N=6, limit 4 vs 10) even when bin-mean rewards are
perfectly aligned.
