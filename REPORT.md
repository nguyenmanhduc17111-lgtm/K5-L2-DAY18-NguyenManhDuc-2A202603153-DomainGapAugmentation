# Báo cáo Day 18

Mã số: 2A202603153
Link fork GitHub: https://github.com/nguyenmanhduc17111-lgtm/K5-L2-DAY18-NguyenManhDuc-2A202603153-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU T4 x2. Rà nhãn và chạy `check` trên máy cá nhân (Windows).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 97 | 25 | 118 | 0 | 4 | 25 |
| real_train (30 ảnh) | 138 | 13 | 143 | 2 | 6 | 32 |

Lỗi nhiều nhất của nhãn gán sẵn là gán thừa: tổng cộng em xóa 57 box, nhiều hơn hẳn số box thêm (10). Lỗi rõ nhất nằm ở `r019` và `r030` của tập test: YOLO26x gán nắp capo của chính xe quay phim, một dải dài sát đáy ảnh, thành `car`. Nếu giữ hai box này thì mọi model đều bị tính là bỏ sót một "xe" không thể phát hiện, làm AP50 car trên tập so sánh thấp giả. Ngoài ra em xóa người đang đi xe đạp hoặc xe máy bị gán thành `person`, các box trùng nằm chồng lên một xe, và vật nhỏ hơn khoảng 12×12 pixel. Số box thêm ít, chủ yếu là xe ở xa và người bị che một phần. Trường hợp khó quyết định là các xe đỗ nối đuôi nhau ở `r028` (tập test) và `r077` (tập train): một box nằm gần trọn trong box xe phía trước, nên phải nhìn kỹ xem đó là một xe khác bị che hay chỉ là box trùng. Em giữ box khi thấy được đường viền riêng của chiếc xe phía sau và xóa khi box chỉ bao một phần của cùng chiếc xe. Sau khi rà, tập train chỉ còn 13 box `person` so với 138 box `car`; sự mất cân bằng này giải thích vì sao lớp person yếu hơn ở mọi lượt train.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.4 | 65.1 | 27.8 | 82.9 |
| synth_only | 31.4 | 42.8 | 20.1 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 31.4 trên ảnh thật, nên gap là 95.5 − 31.4 = 64.1 điểm. Recall trên ảnh thật chỉ 27.0% trong khi precision vẫn 78.6%: model hiếm khi đoán sai, nhưng bỏ sót phần lớn vật thể thật. Trong `results/synth_only_misses.jpg`, ảnh `r028` gần như toàn khung đỏ: hàng xe đỗ sát nhau bên phải và cả chiếc bán tải trắng to ở cận cảnh đều bị bỏ sót. Ở `r020`, model chỉ tìm được hai xe ở giữa đường và người đứng cạnh cột đèn, còn cả dãy xe nhỏ ở xa bị bỏ sót. Một khác biệt lớn giữa hai miền là ảnh mô phỏng CARLA thường có ít vật, xe tách rời nhau, màu sạch và ánh sáng đều, còn ảnh thật có nhiều xe đỗ chồng lấn, bóng cây, ngược sáng, độ tương phản thấp và vết bẩn trên kính chắn gió. Model học từ cảnh mô phỏng "sạch" nên không nhận ra xe bị che một phần hoặc xe nhỏ trong cảnh thật đông đúc. Ngược lại, `real_only` vẫn đạt 82.9 trên ảnh mô phỏng, cho thấy kiến thức từ ảnh thật chuyển sang ảnh mô phỏng dễ hơn chiều ngược lại.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt giữ cố định `real: 1` (30 ảnh thật), `iterations: 400`, `imgsz: 480`, `freeze: 10` và seed 0, để chênh lệch đến từ đúng yếu tố được đổi. Từ `thu1` đến `thu5`, ảnh mô phỏng được lấy ngẫu nhiên, không lọc theo ngày/đêm, mưa hay sương và không dùng `synth.exclude`. Lượt `thu6` mới thêm bộ lọc ngày/đêm.

**thu1 – trộn 200 ảnh synthetic.** Giả thuyết: thêm 200 ảnh mô phỏng cung cấp nhiều ví dụ car và person hơn, giúp AP50 thật tăng so với `real_only`. Kết quả: AP50 thật 51.5 (+5.1 so với `real_only`), car 72.5, person 30.4, precision tăng từ 71.9 lên 79.8. Quyết định: synthetic có ích, lượt sau thử giảm số lượng để xem tỉ lệ ảnh thật cao hơn có tốt hơn không.

**thu2 – giảm còn 100 ảnh synthetic.** Giả thuyết: ít ảnh mô phỏng hơn thì ảnh thật chiếm tỉ trọng lớn hơn trong mỗi batch, có thể tốt hơn cho ảnh thật. Kết quả: AP50 thật 45.8, thấp hơn `thu1` 5.7 điểm và thấp hơn cả `real_only` 0.6 điểm. Car vẫn 68.9 nhưng person tụt xuống 22.7. Quyết định: 100 ảnh synthetic không đủ để bù lượng person ít ỏi của tập thật. Em giữ 100 ảnh ở hai lượt sau để đo riêng tác động của augmentation trên cùng một nền, rồi sẽ ghép với 200 ảnh ở lượt kết hợp.

**thu3 – thêm augmentation đơn giản (lật ngang).** Giả thuyết: cảnh đường phố gần như đối xứng trái phải, nên `fliplr: 0.5` nhân đôi sự đa dạng về hướng xe và vị trí người đi bộ mà không làm sai box. Thay đổi so với `thu2`: chỉ thêm `augment.fliplr`. Kết quả: AP50 thật 50.2 (+4.4 so với `thu2`), person tăng từ 22.7 lên 30.7, recall từ 52.5 lên 57.4. Trong `results/thu3_batch.jpg`, các ảnh `train-s-01-0056` và `train-s-01-0030` đã bị lật (chữ "CARLA" trên xe buýt bị ngược) mà box `person` vẫn ôm sát người đi bộ, vì phép lật chỉ đổi tọa độ x. Xe buýt trong ảnh mô phỏng không có box, khớp với quy tắc nhãn ảnh thật. Quyết định: lật ngang là thay đổi có ích rõ nhất, giữ cho các lượt sau.

**thu4 – thêm augmentation nâng cao (FDA).** Giả thuyết: một phần domain gap đến từ màu và ánh sáng, nên đổi phổ màu của ảnh mô phỏng theo ảnh train thật bằng FDA sẽ giúp model khái quát sang ảnh thật. Thay đổi so với `thu3`: thêm `offline` với `copies: 1`, `style: "fda"`, `apply_to: "synth"`, tức thêm 100 bản sao đã đổi phong cách của 100 ảnh mô phỏng. Ảnh màu tham chiếu chỉ lấy từ `real_train`, không dùng `test_real`. Kết quả: AP50 thật 50.8 (+0.6 so với `thu3`), car 70.0, person 31.6. Trong `results/thu4_augmented.jpg`, ảnh sau FDA có các mảng màu loang tím, xanh và vùng chói sáng không tự nhiên, nhất là ở cảnh đêm và sương. Vật thể vẫn nhận ra và box không đổi vì FDA không dịch chuyển điểm ảnh. Mức tăng 0.6 điểm nhỏ hơn biến động có thể có trên 24 ảnh, nên em chưa coi FDA là cải thiện chắc chắn.

**thu5 – kết hợp các thay đổi có ích.** Giả thuyết: 200 ảnh synthetic (tốt nhất ở `thu1`), lật ngang (tốt ở `thu3`) và FDA (không gây hại ở `thu4`) bổ sung cho nhau. Thay đổi so với `thu4`: tăng `synth.count` từ 100 lên 200, giữ `fliplr: 0.5` và FDA cho ảnh synth (thêm 200 bản sao). Kết quả: AP50 thật 52.0, cao nhất trong các lượt, +5.6 so với `real_only` và +0.5 so với `thu1`. Person đạt 33.0, cao nhất từ trước đến giờ, nhưng car 71.0 thấp hơn `thu1` (72.5) và precision giảm từ 79.8 xuống 71.9. Quyết định: `thu5` là nền tốt nhất đến lúc này. Vì các lượt trước chưa lọc ảnh mô phỏng, lượt sau giữ nguyên `thu5` và chỉ thêm một bộ lọc.

**thu6 – lọc chỉ lấy ảnh mô phỏng ban ngày.** Lần đầu em thử `min_person: 1` để ưu tiên lớp person, nhưng kết quả trùng hệt `thu5`. Kiểm `data/synth.csv` thì cả 448 ảnh đều có ít nhất một người, nên bộ lọc không loại ảnh nào và `train.txt` giống hệt `thu5`. Em bỏ bộ lọc này và chọn tiêu chí có tác dụng thật: `synth.csv` có 224 ảnh ngày và 224 ảnh đêm, trong khi cả 54 ảnh thật đều chụp ban ngày. Giả thuyết: bỏ cảnh đêm, vốn khác ảnh thật nhiều nhất, sẽ thu hẹp domain gap. Thay đổi so với `thu5`: chỉ thêm `synth.night: 0`, vẫn lấy 200 ảnh. Em kiểm `datasets/thu6/train.txt` thì cả 200 ảnh mô phỏng đều có `night = 0`. Kết quả: AP50 thật 52.3 (+0.3 so với `thu5`, +5.9 so với `real_only`). Car tăng mạnh từ 71.0 lên 75.9, cao nhất trong các lượt, nhưng person giảm từ 33.0 xuống 28.7. Có thể ảnh đêm có người đi bộ dưới đèn đường nổi bật trên nền tối, giúp model học hình dáng người, nên bỏ cảnh đêm làm lớp person kém đi. Quyết định: chọn `thu6` theo AP50 chung, nhưng chênh 0.3 điểm với `thu5` là quá nhỏ để khẳng định bộ lọc tốt hơn; nó chủ yếu đổi chất lượng giữa hai lớp.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.4 | 65.1 | 27.8 | 56.6 | 71.9 | 82.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 42.8 | 20.1 | 27.0 | 78.6 | 95.5 |
| thu6 | 30+200+200 | 400 | 480 | 10 | 52.3 | 75.9 | 28.7 | 55.7 | 73.9 | 99.8 |
| thu5 | 30+200+200 | 400 | 480 | 10 | 52.0 | 71.0 | 33.0 | 56.6 | 71.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.5 | 72.5 | 30.4 | 54.9 | 79.8 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 50.8 | 70.0 | 31.6 | 57.4 | 74.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 50.2 | 69.7 | 30.7 | 57.4 | 74.5 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 45.8 | 68.9 | 22.7 | 52.5 | 72.7 | 100.0 |

Cấu hình đã chọn: thu6

Cấu hình `thu6` (30 ảnh thật, 200 ảnh mô phỏng ban ngày, lật ngang và 200 bản sao FDA của ảnh mô phỏng) đạt AP50 thật 52.3, cao hơn `real_only` (46.4) 5.9 điểm. Car đạt 75.9, cao hơn `real_only` 10.8 điểm, còn person chỉ 28.7, gần như không đổi. Phần lớn mức tăng đến từ việc thêm đủ ảnh mô phỏng: chỉ riêng 200 ảnh ở `thu1` đã cho +5.1, trong khi 100 ảnh ở `thu2` không giúp gì (−0.6). Lật ngang là augmentation có ích rõ nhất (+4.4 từ `thu2` sang `thu3`), còn FDA chỉ thêm khoảng 0.5–0.6 điểm ở cả hai lần thử, và lọc ảnh ban ngày thêm 0.3 điểm. Dù đã cải thiện, domain gap vẫn lớn: mọi lượt có ảnh mô phỏng đều đạt gần 100 AP50 trên ảnh mô phỏng nhưng chỉ khoảng 50 trên ảnh thật, và lớp person vẫn yếu (28.7–33.0) vì tập thật chỉ có 13 box person.

Giới hạn quan trọng nhất là em dùng cùng 24 ảnh `test_real` (122 box) vừa để so sánh vừa để chọn cấu hình. Chênh lệch giữa `thu6`, `thu5`, `thu1` và `thu4` chỉ 0.3–1.5 điểm, nhỏ hơn biến động do lấy mẫu ảnh mô phỏng và do huấn luyện; mỗi lượt chỉ chạy một seed. Việc chọn lượt có điểm cao nhất trên chính tập này cũng làm con số 52.3 lạc quan hơn thực tế, vì cấu hình đã được "khớp" với 24 ảnh đó. Kết quả trên tập chấm riêng có thể thấp hơn, và thứ hạng giữa `thu6`, `thu5` và `thu1` có thể đảo ngược. Muốn kết luận chắc hơn cần chạy nhiều seed và đánh giá trên một tập ảnh thật độc lập lớn hơn.
