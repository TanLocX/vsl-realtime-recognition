---
name: dthu-kltn-format
description: >-
  Use this skill whenever writing, editing, structuring, formatting, citing,
  reviewing, or compiling the graduation thesis report (QBC/quyenbc.tex,
  QBC/word/*.tex, or any KLTN/ĐATN document for Trường Đại học Đồng Tháp) so
  every section strictly complies with PHỤ LỤC 24.11.pdf (ĐHĐT).
---

# Quy Chuẩn Trình Bày Báo Cáo KLTN/ĐATN — Trường Đại học Đồng Tháp (Phụ lục 24.11)

Skill này mã hóa toàn bộ quy định bắt buộc từ `QBC/Mau/PHỤ LỤC 24.11.pdf` (*Hướng dẫn trình bày báo cáo Khóa luận tốt nghiệp/Đồ án tốt nghiệp — Trường Đại học Đồng Tháp*).

## Nguyên tắc ưu tiên

Khi có xung đột giữa chuẩn LaTeX chung (ví dụ `scientific-research-latex` dùng `top=2.5cm` hoặc trích dẫn `IEEEtran`) và quy định của Trường Đại học Đồng Tháp, **quy chuẩn trong skill `dthu-kltn-format` luôn được ưu tiên tuyệt đối**.

---

## 1. Cấu trúc bắt buộc (theo đúng thứ tự)

1. **Trang bìa chính** — không đánh số trang (xem mẫu trong [apa-citations-and-forms.md](./references/apa-citations-and-forms.md)).
2. **Trang phụ bìa** — không đánh số trang (có chữ ký GVHD, Chủ nhiệm đề tài, Xác nhận Chủ tịch hội đồng).
3. **Lời cam đoan** — không quá 01 trang, tác giả ký tên.
4. **Lời cảm ơn** — không quá 01 trang, tác giả ký tên.
5. **Mục lục** — liệt kê đúng thứ tự bên dưới, có số trang.
6. **Danh mục các từ viết tắt, kí hiệu** *(nếu có)* — xếp theo thứ tự ABC.
7. **Danh mục các bảng** *(nếu có)* — gồm 3 cột: *Số hiệu bảng*, *Tên bảng*, *Trang*.
8. **Danh mục các hình vẽ, đồ thị** *(nếu có)* — gồm 3 cột: *Số hiệu hình vẽ*, *Tên hình vẽ*, *Trang*.
   > **Lưu ý thứ tự:** Trong Phụ lục 24.11 (trang 5–6), **Danh mục các bảng đặt TRƯỚC Danh mục các hình vẽ, đồ thị**.
9. **PHẦN MỞ ĐẦU** — trình bày đủ các mục (đánh số `1.`, `2.`, ...):
   1. Lý do chọn đề tài
   2. Mục đích (hoặc mục tiêu) nghiên cứu
   3. Nhiệm vụ nghiên cứu *(nếu có)*
   4. Đối tượng và phạm vi nghiên cứu
   5. Giả thuyết khoa học *(nếu có)*
   6. Phương pháp nghiên cứu
   7. Những đóng góp của KLTN/ĐATN
   8. Cấu trúc của KLTN/ĐATN
10. **PHẦN NỘI DUNG** — chia thành `Chương 1.`, `Chương 2.`, ..., `Chương n.`.
11. **KẾT LUẬN VÀ...** *(kiến nghị/khuyến nghị, hướng phát triển của đề tài...)*.
12. **DANH MỤC CÁC CÔNG TRÌNH NGHIÊN CỨU CỦA TÁC GIẢ LIÊN QUAN ĐẾN KLTN/ĐATN ĐÃ CÔNG BỐ** *(nếu có)* — xếp tăng dần theo năm công bố.
13. **TÀI LIỆU THAM KHẢO**.
14. **PHỤ LỤC** *(nếu có)* — chứa số liệu, mẫu biểu, bảng câu hỏi nguyên gốc, mã nguồn dài... **Không được dày hơn phần chính của KLTN/ĐATN**.

---

## 2. Quy chuẩn trang giấy, phông chữ & đánh số trang (`XeLaTeX`)

- **Khổ giấy:** A4 (`210 x 297 mm`), in trên một mặt giấy trắng.
- **Lề trang (bắt buộc):** Trên `3,0 cm`, Dưới `2,5 cm`, Trái `3,0 cm`, Phải `2,0 cm`.
- **Phông chữ:** `Times New Roman`, cỡ **`13 pt` hoặc `14 pt`** thống nhất toàn văn bản.
- **Giãn dòng:** `1,2 -- 1,5` (`\setstretch{1.3}`), mật độ chữ bình thường (không nén/kéo dãn).
- **Khoảng cách đoạn (`before`, `after`):** `4 -- 6 pt`.
- **Thụt đầu dòng (`first line`):** `1,0 -- 1,27 cm`.
- **Vị trí số trang (bắt buộc):** Đánh **ở GIỮA, PHÍA TRÊN đầu mỗi trang giấy**:
  - Trang bìa chính & bìa phụ: **không đánh số**.
  - Từ Lời cảm ơn → hết các Danh mục (từ viết tắt, bảng, hình vẽ): chữ số **La Mã thường (`i, ii, iii, ...`)**.
  - Từ trang đầu phần **MỞ ĐẦU** (`1`) → trang cuối **TÀI LIỆU THAM KHẢO**: chữ số **Ả Rập (`1, 2, 3, ...`)**, không dùng ký tự phụ.
  - Phần **Phụ lục**: đánh ký hiệu riêng (ví dụ: `PL1, PL2, ...` hoặc `P1, P2, ...`).

```latex
\usepackage[left=3cm,right=2cm,top=3cm,bottom=2.5cm]{geometry}
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[C]{\thepage}
\renewcommand{\headrulewidth}{0pt}
\fancypagestyle{plain}{%
  \fancyhf{}
  \fancyhead[C]{\thepage}
  \renewcommand{\headrulewidth}{0pt}
}
```

---

## 3. Tiêu đề chương & Tiểu mục (theo Phụ lục 24.11 & mẫu thực tế Khoa CN&KT)

- Các tiêu đề lớn **`MỞ ĐẦU`**, tên các **`Chương`**, **`KẾT LUẬN VÀ...`**, **`TÀI LIỆU THAM KHẢO`**, **`LỜI CAM ĐOAN`**, **`LỜI CẢM ƠN`**, **`MỤC LỤC`**, **`DANH MỤC...`**: đặt **ở đầu trang**, **căn giữa**, đồng nhất kiểu chữ **`16 pt`, Đậm, Đứng**.
- Trên trang bìa (theo mẫu thực tế đã duyệt của Khoa CN&KT, ĐHĐT trong `QBC/Mau/*.jpg`):
  - Giữ **logo ĐHĐT** (`logokonen.png`) trên bìa chính; khung viền đôi (bìa chính) / khung viền đơn (bìa phụ).
  - Cỡ chữ phân cấp rõ ràng: Tên đề tài **`18 pt` đậm**, `KHÓA LUẬN TỐT NGHIỆP` **`16 pt` đậm**, `TRƯỜNG` / `KHOA` / `NĂM HỌC` **`14 pt` đậm**.
  - Các dòng `BỘ GIÁO DỤC VÀ ĐÀO TẠO`, thông tin SV (`MSSV -- Họ tên`, `Lớp`), `Chuyên ngành`, `Ngành`, `Giảng viên hướng dẫn`, và các mục ký trên bìa phụ để **chữ thường (`13.5 pt`, không in đậm)**.
- **Quy tắc tiểu mục:**
  - Tối đa **4 chữ số** với số đầu là số chương (ví dụ `2.1.2.1`).
  - **Bắt buộc cặp tối thiểu 2 tiểu mục:** tại mỗi nhóm không được chỉ có `2.1.1` mà thiếu `2.1.2`.

| Đề mục | Cỡ chữ | Định dạng |
|---|---|---|
| Mục cấp 1 (`1.1`, `1.2`, ...) | 14 pt | **Đậm, đứng** |
| Nhóm tiểu mục (`1.1.1`, `1.1.2`, ...) | 13 pt | ***Đậm, nghiêng*** |
| Tiểu mục (`1.1.1.1`, `1.1.1.2`, ...) | 13 pt | *Thường, nghiêng* |
| Mục nhỏ tiếp theo (`a, b, c`) | 13 pt | *Thường, nghiêng* |

---

## 4. Bảng biểu, hình vẽ, phương trình & từ viết tắt

- **Đánh số gắn với chương:** `Bảng 1.4`, `Hình 2.1`, phương trình `(1.10)` (nhóm phương trình có thể đánh `(2.1.1)`, `(2.1.2)`).
- **Vị trí tiêu đề bắt buộc:**
  - **Bảng biểu:** đầu đề đặt **PHÍA TRÊN** bảng (in ***đậm, nghiêng*** cho số hiệu, ví dụ: ***Bảng 1.6.*** *Đánh giá...*).
  - **Hình vẽ / sơ đồ / đồ thị:** đầu đề đặt **PHÍA DƯỚI** hình (in ***đậm, nghiêng*** cho số hiệu, ví dụ: ***Hình 1.5.*** *Quy trình...*).
  - **Phương trình toán học:** đánh số đặt trong ngoặc đơn **sát lề phải**; ngay lần xuất hiện đầu tiên của ký hiệu phải giải thích nghĩa và kèm đơn vị tính.
- **Quy tắc trích dẫn bảng/hình trong nội văn:**
  - Phải nêu rõ số hiệu (ví dụ: *"được nêu trong Bảng~\ref{tab:1.6}"*, *"(xem Hình~\ref{fig:1.5})"*).
  - **CẤM** viết *"bảng dưới đây"*, *"hình ở trên"*, *"đồ thị sau đây"*.
- **Trích nguồn ngoài:** Mọi bảng/đồ thị lấy từ nguồn khác phải ghi rõ (ví dụ: *“Nguồn: Bộ Tài chính - 1996”*) và liệt kê đầy đủ trong Tài liệu tham khảo.
- **Bảng/hình khổ ngang:** Hạn chế sử dụng; nếu buộc dùng thì đầu bảng hướng về lề trái của trang.
- **Từ viết tắt:** Không lạm dụng; chỉ viết tắt thuật ngữ xuất hiện nhiều lần. Lần đầu xuất hiện ghi dạng `Tên đầy đủ (Viết tắt)`; liệt kê bảng xếp theo thứ tự **ABC** ở đầu báo cáo.

---

## 5. Tài liệu tham khảo & Trích dẫn (APA kiểu ĐHĐT)

- **Nguyên tắc bắt buộc:** Mọi tài liệu trích dẫn trong bài phải có trong danh mục TLTK và ngược lại (khớp 1--1). Không trích dẫn tài liệu chưa đọc hoặc kiến thức phổ thông.
- **Trích dẫn nội văn (APA — không dùng số `[1]` trong nội văn):**
  - Tác giả Việt Nam: đầy đủ họ, tên, viết tắt tên đệm (`Nguyễn V. A và Trần V. B, 2020`; `Nguyễn T. C và cs., 2019`).
  - Tác giả nước ngoài (gồm cả tác giả Việt công bố bằng tiếng nước ngoài): chỉ ghi họ (`Xue and Liu, 2020`; `Ge et al., 2020`).
  - Cơ quan/tổ chức: dùng tên viết tắt thông dụng (`Bộ GD&ĐT`, `UNESCO`, `WHO`...).
  - Không ghi học hàm, học vị, địa vị xã hội trong trích dẫn.
- **Trích dẫn nguyên văn:**
  - Dưới 2 câu hoặc dưới 4 dòng đánh máy → đặt trong dấu ngoặc kép.
  - Dài hơn → tách thành đoạn riêng, **lùi lề trái thêm `2,0 cm`**, **không** dùng dấu ngoặc kép.
- **Danh mục Tài liệu tham khảo:**
  - Xếp **chung theo thứ tự ABC của họ** (không tách riêng tiếng Việt / tiếng Anh); cơ quan không có tác giả xếp theo chữ cái đầu của tên cơ quan.
  - Đánh số liên tục **`[1].`, `[2].`, ...** ở đầu mỗi mục, các dòng sau **thụt lề treo (*hanging indent*)** tương đương thụt đầu dòng (`1,0 -- 1,27 cm`).
- **Tra cứu chi tiết 9 loại TLTK, mẫu bìa và phiếu chấm điểm:** đọc [./references/apa-citations-and-forms.md](./references/apa-citations-and-forms.md).

---

## 6. Quy trình xác minh trước khi hoàn tất

Sau mỗi lần sửa file `.tex` trong `QBC/`:
1. **Biên dịch đầy đủ:** Chạy `xelatex -interaction=nonstopmode quyenbc.tex` tối thiểu **2 lượt** (thoát mã `0`, không còn `??` hoặc `undefined references` trong `.log`).
2. **Kiểm tra tuân thủ Phụ lục 24.11:**
   - Lề đúng `top=3cm, bottom=2.5cm, left=3cm, right=2cm` (trừ bìa chính/phụ).
   - Số trang nằm **ở giữa, phía trên** (kiểm tra cả trang đầu mỗi chương và trang thường); bìa không số; phần đầu La Mã; MỞ ĐẦU bắt đầu trang `1` Ả Rập; Phụ lục `PL1...`.
   - Thứ tự đúng: Mục lục → Từ viết tắt → **Danh mục bảng** → **Danh mục hình vẽ** → Mở đầu.
   - Tên `MỞ ĐẦU`, `Chương`, `KẾT LUẬN VÀ...`, `TÀI LIỆU THAM KHẢO` căn giữa đầu trang, đồng nhất cỡ chữ.
   - Không có nhóm tiểu mục lẻ (vd có `2.1.1` mà không có `2.1.2`) và không quá 4 cấp số.
   - Caption bảng ở trên, caption hình ở dưới; không còn cụm *"dưới đây"*, *"sau đây"*, *"ở trên"* khi nhắc bảng/hình.
   - Trích dẫn nội văn dùng APA (`(Họ, Năm)`), danh mục đánh `[1].` xếp ABC khớp 1--1.
3. **Kiểm tra trực quan PDF:** Xem lại các trang mới sửa để chắc chắn không mất dấu tiếng Việt, không tràn lề (`Overfull \hbox`), không xé khung/trang trống bất thường.
