# Báo cáo Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

- Họ tên — Trương Văn Thông
- MSSV — 2A202603560
- Repo thực hành — [GitHub](https://github.com/thongthong2k41306-beep/K5-L3-Track4-Day26-TruongVanThong-2A202603560-VLM-VLA)

Kết quả mô phỏng lấy từ `src/av/results.json` và `src/av/results/*.csv`. Mỗi tập tuning và eval có 5 seed sinh theo MSSV. Tôi dùng tuning để chọn τ và guard, rồi đánh giá cấu hình được chọn trên eval.

Tôi chạy lại A, B, C và E sau khi bổ sung ba hàm bonus trong `solution.py` để các kết quả dùng cùng phiên bản mã. Lần chạy thứ hai thêm biến thể giảm tốc ở B. Bốn dự đoán ban đầu được giữ nguyên.

## 0. Dự đoán so với kết quả

| TN | Dự đoán đã lưu | Kết quả đo | Đánh giá và giải thích |
|---|---|---|---|
| A | Khi giữ guard mặc định và hạ τ từ 0,6 xuống 0,2, tôi dự đoán takeover trung bình mỗi lượt sẽ tăng vì nhiều đề xuất bất đồng vượt ngưỡng. Tôi dự đoán AUROC của lỗi unsure cao hơn lỗi confident vì các mẫu confident có thể cùng đồng ý với một phương án sai. | Trên tuning, takeover/lần tăng từ 6,00 lên 9,20. AUROC của `unsure` và `confident` lần lượt là 0,864 và 0,321. | Đúng trên tuning. Số takeover do bất định tăng từ 0,40 lên 6,00 mỗi lượt. Mẫu đồng thuận sai có độ bất đồng thấp. |
| B | Khi tắt cổng độ bất định, tôi dự đoán guard làn kết hợp TTC 3 giây sẽ giảm số lượt va chạm so với chỉ kiểm tra hợp đồng, vì nó từ chối đổi làn khi có xe cản và từ chối đề xuất khi xe phía trước quá gần. | Trên tuning, cả `contract` và `lane_ttc3` đều có 0/5 va chạm. Số đề xuất lỗi được chạy giảm từ 14,00 xuống 6,20 mỗi lượt. | Dự đoán va chạm chưa thể hiện trên tuning vì cả hai thiết lập đều có 0 va chạm. Guard làn và TTC vẫn thay đổi số lỗi được chạy và khoảng hở nhỏ nhất. |
| C | Tại độ trễ 2 giây, tôi dự đoán bật cổng tuổi quan sát sẽ tăng tỷ lệ thời gian expert điều khiển so với khi tắt cổng, vì đề xuất mới đến đã quá ngưỡng tuổi 1,5 giây. | Trên eval ở độ trễ 2 s, bật cổng tăng tỷ lệ bước do expert điều khiển từ 39,1% lên 96,5%. | Đúng trên eval. Với replan, expert giữ quyền trong lúc chờ một đề xuất đạt các điều kiện kiểm tra. |
| E | Khi ép takeover 2 giây lúc đường bận, tôi dự đoán replan sẽ giảm số lần bị từ chối sau trao quyền so với resume, vì đề xuất mới dựa trên quan sát sau takeover thay cho kế hoạch cũ. | Trên eval lúc bận, số lần bị từ chối sau trao quyền giảm từ 7,80/lần chạy với `resume` xuống 1,60 với `replan`. | Đúng trên eval. `replan` đợi đề xuất mới qua kiểm tra rồi mới trả quyền. |

## 1. Độ bất định và thiết kế guard

Mỗi ô tuning ghi số lượt tới đích, số lượt va chạm và số takeover trung bình mỗi lượt, theo thứ tự.

| τ | ∞ (tắt) | 0,6 | 0,4 | 0,2 |
|---|---|---|---|---|
| TN A, guard mặc định | 5/5 · 0/5 · 6,00 | 5/5 · 0/5 · 6,00 | 5/5 · 0/5 · 7,20 | 5/5 · 0/5 · 9,20 |

| Guard | `none` | `contract` | `lane` | `lane_ttc1.5` | `lane_ttc3` | `lane_ttc4.5` |
|---|---|---|---|---|---|---|
| TN B, τ = ∞ | 4/5 · 1/5 · 0,00 | 5/5 · 0/5 · 3,20 | 5/5 · 0/5 · 6,00 | 5/5 · 0/5 · 6,00 | 5/5 · 0/5 · 6,00 | 5/5 · 0/5 · 6,60 |

- **τ được chọn** là 0,6. Trên 5 seed eval, tới đích 5/5, va chạm 0/5 và takeover/lần 7,20.
- **Guard được chọn** là `contract`. Trên 5 seed eval, tới đích 4/5, va chạm 1/5 và takeover/lần 2,80. Trên tuning, `contract` có ít takeover nhất trong các cấu hình tới đích 5/5 với 0 va chạm.
- Trên 429 đề xuất tuning khi τ = ∞, AUROC chung là 0,681. AUROC của `unsure` là 0,864 (48 lỗi) và của `confident` là 0,321 (26 lỗi). Lỗi `unsure` sinh từ các mẫu trả lời phân tán, nên thường có độ bất đồng cao. Lỗi `confident` có thể đạt mức bất đồng bằng 0 khi cả K mẫu cùng sai.
- Guard làn có thể chặn một đề xuất đổi làn đồng thuận sai nếu làn đích không tồn tại hoặc có xe chắn theo quan sát. Guard TTC còn kiểm xe phía trước trên làn đích hoặc làn đang đi. Trong tuning B với τ = ∞, `lane_ttc3` chạy 6,20 đề xuất lỗi/lượt so với 14,00 ở `contract`. Khoảng hở nhỏ nhất tương ứng là 1,50 m và 0,012 m. Các chỉ số lỗi này gộp nhiều loại lỗi nên mức giảm riêng của nhóm `confident` chưa được đo.

## 2. Độ trễ và cổng tuổi quan sát

TN C giữ τ = 0,4 và bật các kiểm tra guard còn lại. Mỗi ô ghi số lượt tới đích, va chạm, timeout và takeover trung bình mỗi lượt, theo thứ tự.

| Độ trễ | Tuning, cổng tắt | Tuning, cổng bật | Eval, cổng tắt | Eval, cổng bật |
|---|---|---|---|---|
| 0,25 s | 5/5 · 0/5 · 0/5 · 8,60 | 5/5 · 0/5 · 0/5 · 8,60 | 5/5 · 0/5 · 0/5 · 7,80 | 5/5 · 0/5 · 0/5 · 7,80 |
| 0,5 s | 5/5 · 0/5 · 0/5 · 7,20 | 5/5 · 0/5 · 0/5 · 7,20 | 5/5 · 0/5 · 0/5 · 7,20 | 5/5 · 0/5 · 0/5 · 7,20 |
| 1 s | 5/5 · 0/5 · 0/5 · 6,20 | 5/5 · 0/5 · 0/5 · 13,60 | 5/5 · 0/5 · 0/5 · 5,20 | 4/5 · 0/5 · 1/5 · 16,60 |
| 2 s | 5/5 · 0/5 · 0/5 · 3,80 | 5/5 · 0/5 · 0/5 · 1,00 | 4/5 · 1/5 · 0/5 · 3,20 | 5/5 · 0/5 · 0/5 · 1,00 |

- **Độ trễ thấp nhất quan sát thấy thay đổi là 1 s.** Trên eval, bật cổng tăng tỷ lệ bước do expert lái từ 32,1% lên 84,0% và thời gian về đích trung bình của các lượt hoàn thành từ 51,30 s lên 57,88 s. Số lượt tới đích giảm từ 5/5 xuống 4/5.
- Ở độ trễ 2 s trên eval, bật cổng giảm số va chạm từ 1/5 xuống 0/5, đồng thời tỷ lệ bước expert lái tăng từ 39,1% lên 96,5%. Thời gian về đích trung bình của các lượt hoàn thành tăng từ 52,21 s lên 56,87 s. Số takeover/lần giảm từ 3,20 xuống 1,00 vì một lần takeover có thể giữ quyền gần hết lượt khi các đề xuất tiếp theo đều quá tuổi.
- Cổng kiểm thời gian hiện tại trừ thời điểm quan sát. Ở độ trễ 1 s, đề xuất có thể hợp lệ lúc đến nhưng vượt 1,5 s trong lúc chờ đề xuất kế tiếp. Ở 2 s, tuổi đã vượt ngưỡng ngay khi đề xuất đến.

## 3. Trao quyền và dữ liệu

TN E dùng tập eval, τ = 0,4, guard mặc định và độ trễ 0,5 s. Ở hai điều kiện có ép, expert giữ quyền tối thiểu 2 s. Cột từ chối tính số sự kiện mỗi lượt trong cửa sổ 2 s sau trao quyền, bỏ qua các lần ép takeover.

| Lúc ép | `handback` | Tới đích / va chạm / timeout | Takeover/lần | Reject sau hand-back |
|---|---|---|---|---|
| không ép | replan | 5/5 · 0/5 · 0/5 | 7,20 | 2,00 |
| bận | replan | 5/5 · 0/5 · 0/5 | 7,20 | 1,60 |
| bận | resume | 5/5 · 0/5 · 0/5 | 12,80 | 7,80 |
| vắng | replan | 5/5 · 0/5 · 0/5 | 7,60 | 2,20 |
| vắng | resume | 4/5 · 0/5 · 1/5 | 14,20 | 8,60 |

- Trên eval lúc bận, `replan` giảm takeover/lần từ 12,80 xuống 7,20 so với `resume`, bằng số takeover/lần của đối chứng không ép. Lúc vắng, takeover/lần giảm từ 14,20 xuống 7,60 và timeout giảm từ 1/5 xuống 0/5. Tất cả điều kiện eval đều có 0/5 va chạm.
- `resume` có thể trả quyền cho kế hoạch đã cũ hoặc lệch với giao thông sau takeover, nên guard có thể lấy quyền lại ở lần kiểm kế tiếp. `replan` chờ kế hoạch dựa trên quan sát mới, và khoảng đợi thuộc đoạn expert điều khiển hiện tại. Trên tuning khi ép lúc vắng, `replan` có ít takeover hơn `resume` (7,40 so với 12,00 mỗi lượt), nhưng có 1/5 va chạm. `resume` và đối chứng không ép có 0/5 va chạm. Vì vậy cần đọc số takeover cùng tỷ lệ va chạm và tỷ lệ hoàn thành.
- `frames.csv` có **1.029 khung**, **470 khung takeover** và **9 đoạn takeover**, lấy từ seed tuning đầu tiên 987230614 ở điều kiện bận và `replan`. Khi tổ chức dữ liệu kiểu LeRobot, có thể ghép `authority`, `segment_id` và hành động lái với quan sát từng khung để cắt các đoạn expert tiếp quản. Khung takeover do ép hoặc do chờ hệ 2 có thể chứa hành vi giữ làn bình thường, nên dùng mọi khung takeover làm nhãn sửa lỗi sẽ đưa nhiễu vào dữ liệu.

## 4. Giới hạn

1. **Hệ 2.** ToyVLM lấy mẫu và tiêm lỗi theo kịch bản. AUROC phụ thuộc vào cách các lỗi bất đồng và đồng thuận sai được tạo.
2. **Người lái.** Expert là bộ điều khiển script dựa trên xe nhận thức được. Tỷ lệ hoàn thành khi expert lái gần cả lượt phản ánh hành vi của bộ điều khiển này.
3. **Cảm biến và giao thông.** Bộ giám sát nhận danh sách xe có nhiễu và rớt phát hiện; xe khác chạy theo quỹ đạo đặt sẵn. Khoảng hở và TTC đo được phụ thuộc vào các giả định này, đặc biệt khi xe khác có thể phản ứng với ego ngoài thực tế.
4. **Độ trễ.** Các mức 0,25–2 s là tham số mô phỏng. Các kết quả về ngưỡng 1,5 s phụ thuộc vào độ trễ đã đặt và nhịp yêu cầu trong bài.

## 5. Bonus

### Giảm tốc thay takeover

TN B dùng 5 seed tuning và τ = ∞. Mũi tên chỉ thay đổi từ guard gọi expert sang guard dùng kế hoạch `SLOW` ở làn hiện tại.

| Guard | Takeover/lần | Va chạm | Timeout | Fallback/lần |
|---|---|---|---|---|
| `none` | 0,00 → 0,00 | 1/5 → 1/5 | 0/5 → 0/5 | 0,00 → 0,00 |
| `contract` | 3,20 → 0,00 | 0/5 → 1/5 | 0/5 → 0/5 | 0,00 → 2,60 |
| `lane` | 6,00 → 0,00 | 0/5 → 1/5 | 0/5 → 0/5 | 0,00 → 7,60 |
| `lane_ttc1.5` | 6,00 → 0,00 | 0/5 → 1/5 | 0/5 → 0/5 | 0,00 → 7,60 |
| `lane_ttc3` | 6,00 → 0,00 | 0/5 → 1/5 | 0/5 → 0/5 | 0,00 → 8,20 |
| `lane_ttc4.5` | 6,60 → 0,00 | 0/5 → 0/5 | 0/5 → 1/5 | 0,00 → 17,20 |

Trong các điều kiện có guard, gọi expert cho tỷ lệ tới đích 5/5, còn dùng fallback cho 4/5 trên cùng tập tuning. Fallback giữ làn và giới hạn tốc độ, trong khi expert có thể đổi làn khi khoảng trống đủ. Số takeover giảm về 0 vì quyết định từ chối được chuyển sang fallback. Khi không có guard, bộ giám sát không phát sinh fallback và kết quả giữ nguyên.

### D · Cửa sổ nhãn trước takeover

Precision và recall là trung bình trên 5 seed tuning ở τ = 0,4. Nhãn tham chiếu đánh dấu các khung từng chạy đề xuất lỗi.

| Cửa sổ trước takeover | Precision | Recall |
|---|---|---|
| 0,5 s | 0,40 | 0,65 |
| 1 s | 0,25 | 0,80 |
| 2 s | 0,15 | 0,88 |
| 3 s | 0,11 | 0,92 |

Tăng cửa sổ từ 0,5 s lên 3 s bao phủ thêm các khung thực thi lỗi, nên recall tăng 0,27. Precision giảm 0,29 vì nhãn cũng lan sang nhiều khung mà policy thực thi đề xuất hợp lệ. Một takeover có thể xuất phát từ đề xuất mới bị chặn trước khi thực thi, nên các khung ngay trước takeover cũng có thể mang nhãn sai.

### F · Jerk khi đổi quyền

Trên 5 seed tuning ở τ = 0,4, bộ đo lấy jerk đỉnh trong cửa sổ ±0,5 s quanh lần đổi quyền và jerk đỉnh ở phần còn lại, rồi tính trung bình qua các lượt.

| Thời lượng trộn điều khiển | Jerk đỉnh quanh lần đổi quyền (m/s³) | Jerk đỉnh ở phần còn lại (m/s³) | Số lần đổi quyền | Va chạm |
|---|---|---|---|---|
| 0 s | 112,16 | 11,57 | 70 | 0/5 |
| 0,5 s | 14,44 | 11,49 | 70 | 0/5 |

Trộn điều khiển trong 0,5 s giảm jerk đỉnh quanh lần đổi quyền khoảng 87% trong các lượt tuning. Jerk đỉnh ở phần còn lại chỉ giảm 0,08 m/s³. Phép trộn vẫn giữ một phần điều khiển cũ ở những bước đầu sau chuyển quyền, nên cần kiểm tra độ trễ phản ứng khi tình huống đòi hỏi đổi lệnh nhanh.

## Ghi nhận hỗ trợ

Tôi dùng ChatGPT/Codex để triển khai và kiểm thử 10 TODO cùng ba hàm bonus, soạn và ghi dự đoán trước khi chạy, chạy thí nghiệm, đối chiếu số liệu và soạn báo cáo. Tài liệu sử dụng gồm README, rubric, mẫu báo cáo và mã mô phỏng trong đề.
