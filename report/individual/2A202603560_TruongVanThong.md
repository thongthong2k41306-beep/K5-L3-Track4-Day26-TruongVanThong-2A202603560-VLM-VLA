# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên — Trương Văn Thông
- MSSV — 2A202603560
- Repo — [GitHub](https://github.com/thongthong2k41306-beep/K5-L3-Track4-Day26-TruongVanThong-2A202603560-VLM-VLA)

Số liệu lấy từ `src/robot/results.json` và `src/robot/results/*.csv`. Các thí nghiệm dùng mô phỏng 2D với NumPy và tay Panda trong MuJoCo. Mỗi tập tuning và eval có 5 seed sinh theo MSSV. Các cấu hình được chọn trên tập tuning.

Tôi chạy lại A, B, C/C2 và E sau khi bổ sung hai hàm bonus trong `solution.py` để kết quả dùng cùng phiên bản mã. Lần chạy thứ hai thêm biến thể sửa chunk ở B và operator mô phỏng có lỗi ở E. Bốn dự đoán ban đầu được giữ nguyên.

## 0. Dự đoán so với kết quả

| TN | Dự đoán đã lưu | Kết quả đo | Đánh giá | Giải thích |
|---|---|---|---|---|
| A | Khi giữ nguyên guard và hạ τ từ 0,05 xuống 0,01, tôi dự đoán số takeover trung bình mỗi lượt sẽ tăng và số lượt va chạm sẽ giảm, vì nhiều chunk có các mẫu bất đồng bị chặn trước khi chạy. | Trên tuning, takeover/lần tăng từ 0,20 lên 1,20. Cả hai mức đều có 0/5 va chạm. | Đúng một phần | Ngưỡng thấp khiến nhiều lượt kích hoạt cổng bất định hơn. Số va chạm đã bằng 0 ở τ = 0,05 trên tập này. |
| B | Khi tắt cổng bất định và tăng biên guard từ 0 lên 0,08, tôi dự đoán số lượt va chạm sẽ giảm và số takeover trung bình mỗi lượt sẽ tăng, vì guard loại sớm hơn các quỹ đạo đi sát vật cản. | Trên tuning, takeover/lần tăng từ 0,20 lên 1,80. Khoảng hở nhỏ nhất tăng từ 0,013 lên 0,047 m. Cả hai biên đều có 0/5 va chạm. | Đúng một phần | Biên lớn chặn thêm những quỹ đạo sát vật cản. Mức thay đổi quan sát được ở khoảng hở và số takeover. |
| C | Trong thí nghiệm Panda, tôi dự đoán body_guard cho ít lượt va chạm hơn point_guard, vì đầu công cụ có thể đi qua trong khi thân tay vẫn chạm cột. Trong C2, khi khối dời 4 cm, tôi dự đoán replan nhấc được khối ở nhiều lượt hơn resume, vì nó cập nhật lại vị trí khối. | Trên tuning của C, cả hai guard có 0/5 va chạm và nhấc khối 1/5. Trên eval của C2, replan nhấc khối 4/5 và resume 0/5. | Đúng phần C2 | Các quỹ đạo đo được với hai guard cho cùng số va chạm. Khi khối dời, replan quan sát lại khối và cập nhật đường tiếp cận. |
| E | Khi đích dời trong takeover đầu tiên, tôi dự đoán replan cho nhiều lượt tới đích hơn và ít takeover trung bình mỗi lượt hơn resume, vì policy nhận được vị trí đích mới. Đổi lại, mỗi lần replan thêm 2 bước chờ. | Trên eval khi đích dời, replan đạt 5/5 và 1,80 takeover/lần, còn resume đạt 4/5 và 2,00 takeover/lần. | Đúng trên eval | Replan dùng đích vừa quan sát. Resume giữ đích đã quan sát trước takeover. |

## 1. Độ bất định và biên guard

Các ô tuning ghi số lượt tới đích, số lượt va chạm và số takeover trung bình mỗi lượt, theo thứ tự.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A, biên 0,025 m | 5/5 · 0/5 · 0,20 | 5/5 · 0/5 · 0,20 | 5/5 · 0/5 · 0,20 | 5/5 · 0/5 · 1,20 |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B, τ = ∞ | 5/5 · 0/5 · 0,20 | 5/5 · 0/5 · 0,20 | 5/5 · 0/5 · 1,20 | 5/5 · 0/5 · 1,80 |

- **τ được chọn** là 0,02. Trên 5 seed eval, tới đích 5/5, va chạm 0/5, takeover/lần 1,20 và `min_clearance` nhỏ nhất 0,01169 m.
- **Biên được chọn** là 0,0 m. Trên 5 seed eval, tới đích 5/5, va chạm 0/5 và takeover/lần 0,60.
- Trên tuning A, hạ τ từ 0,05 xuống 0,01 thêm 1,00 takeover/lần và tăng khoảng hở nhỏ nhất từ 0,013 m lên 0,019 m. Trên tuning B, tăng biên từ 0 lên 0,08 thêm 1,60 takeover/lần và tăng khoảng hở nhỏ nhất từ 0,013 m lên 0,047 m. Cả bốn điều kiện ở hai phép so sánh đều có 0/5 va chạm.
- Cổng τ phản ứng với bất đồng giữa các mẫu, kể cả khi chunk được đề xuất vẫn qua kiểm tra hình học. Guard kiểm tra riêng tốc độ, vùng làm việc, tuổi quan sát và khoảng cách quét nên có thể chặn một bước quá dài ngay cả khi các mẫu cùng đề xuất bước đó. Trong tuning A, tổng số takeover/lần bằng 0,20 ở cả τ = 0,02 và τ = ∞, nhưng lý do ghi nhận lần lượt là bất định và guard. Nhật ký ghi lý do ưu tiên khi cổng bất định đã kích hoạt.

## 2. Tay Panda (TN C và C2)

Các ô tuning ghi số lượt nhấc khối, số lượt va chạm và số takeover trung bình mỗi lượt, theo thứ tự.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | 0/5 · 0/5 · 0,00 | 1/5 · 0/5 · 14,80 | 1/5 · 0/5 · 14,80 | 5/5 · 0/5 · 16,20 |

- `body_guard_tau` được chọn trên tuning. Trên eval, nhấc khối 5/5, va chạm 0/5, takeover/lần 14,20 và khoảng hở nhỏ nhất 0,08553 m. Trên tuning, thêm cổng τ vào guard thân làm số lỗi được chạy giảm từ 3,40 xuống 0,00 mỗi lượt, đồng thời số lần nhấc khối tăng từ 1/5 lên 5/5.
- Hai guard điểm và thân có cùng khoảng hở nhỏ nhất 0,08863 m trên tuning. Về hình học, khi kiểm đoạn chuyển động dưới đỉnh cột, guard thân cộng bán kính bàn tay mô hình hóa 0,05 m vào vùng cấm. Chẳng hạn, nếu bán kính cột quan sát được là 0,03 m và biên là 0,025 m, ngưỡng kiểm từ tâm cột là 0,055 m với guard điểm và 0,105 m với guard thân. Một đoạn có khoảng cách nhỏ nhất 0,08 m sẽ qua guard điểm và bị guard thân từ chối. Đây là phép tính minh họa, còn số va chạm đo được ở cả hai thiết kế đều bằng 0/5.
- Ở C2, khi khối dời 4 cm, trên eval `replan` nhấc khối 4/5 với 21,80 takeover/lần. `resume` nhấc khối 0/5 với 13,80 takeover/lần. Trên tuning, số nhấc khối tương ứng là 5/5 và 0/5. `replan` quan sát lại và lập đường từ tư thế hiện tại đến vị trí mới của khối. `resume` tiếp tục đường đến vị trí cũ. Số takeover của C2 là tổng trong lượt, và độ dài lượt eval cũng khác nhau (472 so với 319 bước theo bảng tóm tắt).
- Camera RGB-D và detector ngưỡng màu cung cấp tâm và bán kính cột ước lượng. Nếu ảnh độ sâu thấy cả mặt bên, bán kính ước lượng có thể lớn lên và guard loại thêm đường tiếp cận. Ước lượng bán kính quá nhỏ làm vùng cấm nhỏ đi. `min_clearance` ở đây là khoảng hở của TCP so với cột thật trong mô phỏng khi TCP ở dưới đỉnh cột.

## 3. Trao quyền và dữ liệu (TN E)

Seed eval với τ = 0,02, biên 0,05 m và expert script. Khi bật điều kiện dời, đích xê dịch 0,15 đơn vị mô phỏng trong takeover đầu tiên. Lỗi/lượt là số chunk lỗi được chạy trung bình.

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt | Số bước | Đoạn takeover/lần |
|---|---|---|---|---|---|---|---|
| replan | không | expert | 5/5 | 1,80 | 0,00 | 17,6 | 1,80 |
| replan | có | expert | 5/5 | 1,80 | 0,00 | 21,6 | 1,80 |
| resume | có | expert | 4/5 | 2,00 | 2,20 | 78,4 | 1,00 |

- Khi đích dời trên eval, `replan` giảm takeover/lần từ 2,00 xuống 1,80, giảm chunk lỗi được chạy từ 2,20 xuống 0,00 mỗi lượt và tăng số lượt tới đích từ 4/5 lên 5/5. Điều kiện `resume` có 1/5 timeout. Với `replan`, điều kiện đích dời và đối chứng cùng tới đích 5/5 và có 1,80 takeover/lần, nhưng đích dời làm số bước trung bình tăng từ 17,6 lên 21,6.
- `resume` giữ niềm tin về vị trí đích cũ. Sau takeover, chunk mới dựa trên niềm tin đó có thể đưa robot trở lại hướng cũ và tạo thêm lần guard từ chối. Trên eval với đích dời, guard kích hoạt 1,20 lần/lượt ở `resume` và 1,00 ở `replan`. `replan` thêm 2 bước đứng yên mỗi lần trả quyền, tương ứng 40 ms ở 50 Hz trong mô phỏng 2D.
- Số đoạn lấy bằng trung bình cột `n_segments` trong `handback.csv`. Một đoạn gom các bước takeover liền nhau và có chỉ số kết thúc loại trừ. Các bước `hold` của replan tách các đoạn, nên số đoạn và số chu kỳ takeover có thể khác nhau. Với dữ liệu kiểu LeRobot, có thể ghép nhãn quyền theo bước với quan sát và hành động để chọn các đoạn expert sửa lỗi. Nếu chỉ học từ đoạn expert, tập huấn luyện sẽ tập trung vào các tình huống đã gần lỗi và có thể thiếu hành vi tự chạy bình thường.

## 4. Giới hạn

1. **Policy.** Toy VLA tạo chunk từ bộ lập kế hoạch và tiêm lỗi theo các dạng có sẵn. Mức hữu ích của τ phụ thuộc vào tương quan giữa bất đồng mẫu và lỗi trong cơ chế tiêm đó.
2. **Detector.** Mô phỏng 2D tạo nhiễu tâm và thu nhỏ bán kính; Panda dùng phân ngưỡng màu và độ sâu. Độ nhạy theo biên guard trong các kết quả trên gắn với những dạng sai số này.
3. **Operator.** Expert 2D là bộ lập kế hoạch script, còn takeover trên Panda chạy chunk danh định. Số takeover và tỷ lệ thành công phụ thuộc vào chất lượng các bộ điều khiển này, vốn không mô hình hóa trễ phản xạ hay lỗi thao tác của con người.
4. **Độ trễ.** Tuổi quan sát và bước chờ trong lab là tham số mô phỏng. Mức 40 ms ở TN E là thời gian theo tick mô phỏng, chưa bao gồm thời gian cảm biến, suy luận và điều khiển trên phần cứng.

## 5. Bonus

### D · Ensemble học được

Trên 5 seed tuning, với τ = ∞ và `n_exec = 4`, AUROC của bất đồng giữa 5 mẫu là **0,62**, còn ACC từ một mẫu là **0,93**. Khoảng **19%** chunk trong nhóm K = 5 được gắn nhãn lỗi, theo độ lệch của ensemble đã học và không tiêm lỗi. Trung vị thời gian suy luận đo trên CPU là **0,066 ms** với K = 5 và **0,035 ms** với K = 1. ACC tận dụng phần chồng lấp giữa hai chunk kế tiếp. Phép tính AUROC bỏ chu kỳ đầu của ACC vì chưa có chunk trước để đối chiếu.

### F · Jerk khi đổi quyền

Trên 5 seed tuning, với τ = 0,02 và `n_exec = 8`, trung bình jerk cực đại quanh lần đổi quyền là **0,1123** với **1 sự kiện**. Ở biên chunk thường, giá trị là **0,0430** với **4 sự kiện**. Jerk ở đây là độ lớn sai phân bậc ba của vị trí theo bước. Mẫu đổi quyền chỉ có một sự kiện nên chênh lệch này cần được kiểm tra trên thêm lượt trước khi khái quát.

### G · Độ trễ quy đổi theo tick điều khiển

| Cấu hình | Chi phí mỗi chu kỳ | Nguồn | Số bước trễ | Takeover/lần khi chạy 4 bước | Takeover/lần khi chạy 8 bước |
|---|---|---|---|---|---|
| `none` | 0 ms | Đối chứng đặt sẵn | 0 | 0,80 | 0,80 |
| `this_cpu` | 0,079 ms | Trung vị đo từ EnsembleVLA với K = 5 trên CPU máy này | 1 | 0,60 | 0,80 |
| `smolvla_orin` | 200 ms | Giá trị lấy từ số báo cáo cho SmolVLA trên Jetson Orin Nano theo cấu hình lab | 10 | 4,00 | 2,00 |

Trên 5 seed tuning ở τ = 0,02, cả sáu điều kiện đều tới đích 5/5 và va chạm 0/5. Lab làm tròn lên theo tick 20 ms, nên 0,079 ms được mô phỏng thành 1 bước trễ. Với cấu hình trễ 10 bước, cổng guard kích hoạt 3,60 lần/lượt khi chạy 4 bước/chunk và 2,00 lần/lượt khi chạy 8 bước/chunk. Quan sát cũ có thể vượt giới hạn tuổi hoặc làm điểm bắt đầu của chunk lệch khỏi vị trí hiện tại. Số 200 ms là đầu vào mô phỏng, còn 0,079 ms là số đo của ensemble trên CPU.

### Sửa chunk thay cho takeover

TN B trên 5 seed tuning với τ = ∞.

| Biên (m) | Takeover/lần, gốc → sửa chunk | Tới đích, gốc → sửa chunk | Timeout, gốc → sửa chunk |
|---|---|---|---|
| 0,0 | 0,20 → 0,00 | 5/5 → 5/5 | 0/5 → 0/5 |
| 0,025 | 0,20 → 0,00 | 5/5 → 5/5 | 0/5 → 0/5 |
| 0,05 | 1,20 → 0,60 | 5/5 → 5/5 | 0/5 → 0/5 |
| 0,08 | 1,80 → 0,60 | 5/5 → 4/5 | 0/5 → 1/5 |

Các điều kiện đều có 0/5 va chạm. Ở biên 0,08 m, bản sửa giữ phần đầu an toàn rồi đứng yên ở phần còn lại, vì vậy có thể tiếp tục từ chối đường tiến trong lượt sau. Số bước trung bình ở biên này tăng từ khoảng 18 lên 140 khi dùng sửa chunk.

### Người vận hành mô phỏng có lỗi

TN E trên 5 seed eval khi đích dời, τ = 0,02 và biên 0,05 m.

| Trao quyền | Người vận hành | Tới đích | Va chạm | Timeout | Takeover/lần |
|---|---|---|---|---|---|
| replan | Expert | 5/5 | 0/5 | 0/5 | 1,80 |
| replan | SurrogateOperator | 4/5 | 1/5 | 0/5 | 2,00 |
| resume | Expert | 4/5 | 0/5 | 1/5 | 2,00 |
| resume | SurrogateOperator | 3/5 | 1/5 | 1/5 | 2,00 |

Ở cả hai chế độ trao quyền, thay expert bằng surrogate làm giảm số lượt tới đích một lượt và tăng số lượt va chạm một lượt. Với `resume`, hai operator có cùng 2,00 takeover/lần. Vì vậy, số takeover riêng lẻ bỏ qua thay đổi về chất lượng can thiệp trong điều kiện này.

## Ghi nhận hỗ trợ

Tôi dùng ChatGPT/Codex để đọc hướng dẫn lab, triển khai và kiểm thử 10 TODO cùng hai hàm bonus, gợi ý và ghi bốn dự đoán trước khi chạy, chạy bonus, đối chiếu số liệu và soạn báo cáo. Tài liệu đã dùng gồm README, rubric, mẫu báo cáo và mã mô phỏng của đề bài.
