---
name: scientific-research-latex
description: >-
  Use this skill when writing, structuring, formatting, reviewing, or compiling
  scientific research papers, graduation theses, and academic reports in LaTeX
  (XeLaTeX) following IMRaD, IEEE/APA, and Vietnamese academic typography standards
  (Nghị định 30/2020/NĐ-CP, TCVN).
---

# Quy Chuẩn Biên Soạn & Dàn Trang Nghiên Cứu Khoa Học Bằng LaTeX

Áp dụng cho khóa luận tốt nghiệp, báo cáo nghiên cứu khoa học và bài báo học thuật biên soạn bằng LaTeX (`XeLaTeX`).

---

## 1. Cấu Trúc & Văn Phong Nghiên Cứu Khoa Học

### 1.1. Khung logic chuẩn (IMRaD mở rộng cho Khóa luận)
1. **Mở đầu:** Bối cảnh thực tiễn → Khoảng trống nghiên cứu (*Research Gap*) → Mục tiêu, đối tượng, phạm vi, phương pháp nghiên cứu và đóng góp chính.
2. **Tổng quan & Cơ sở lý thuyết:** Tổng hợp, đối chiếu các công trình liên quan (nêu rõ ưu/nhược điểm) và nền tảng toán học/thuật toán làm cơ sở cho giải pháp.
3. **Phương pháp đề xuất:** Thiết kế kiến trúc, biểu diễn đặc trưng, công thức toán học, thuật toán và quy trình thu thập/xử lý dữ liệu sao cho người khác **có thể tái lập được** (*Reproducibility*).
4. **Thực nghiệm & Thảo luận:** Cấu hình phần cứng/phần mềm, bộ dữ liệu và cách chia tập (tránh rò rỉ dữ liệu), độ đo định lượng, kết quả so sánh (*Baseline* vs *Đề xuất*, *Ablation Study*) và **phân tích lỗi** (*Error Analysis* / hạn chế).
5. **Kết luận & Hướng phát triển:** Đối chiếu kết quả đạt được với mục tiêu ban đầu (chỉ khẳng định dựa trên số liệu đo thực tế) và hướng mở rộng.

### 1.2. Chuẩn mực văn phong & trích dẫn nội văn
- **Khách quan, chính xác:** Tránh văn phong cảm tính, khẩu ngữ hoặc khẳng định suông (*"rất tốt", "hoàn hảo"*); mọi nhận định phải gắn với số liệu, trích dẫn hoặc dẫn chứng cụ thể.
- **Tính kết nối nội văn (*Referential Integrity*):** Không đặt bảng, hình ảnh, biểu thức hay thuật toán đứng cô độc. Mọi đối tượng đều phải được **giới thiệu trước** bằng câu dẫn (dùng `~` không ngắt dòng) và **phân tích ý nghĩa sau** khi xuất hiện.
- **Tính tự giải thích (*Self-explanatory*):** Tiêu đề hình/bảng cần nêu rõ đối tượng, phạm vi và điều kiện đo để người đọc hiểu độc lập khi đọc lướt.

---

## 2. Cấu Hình Biên Dịch & Vi Mô Kiểu Chữ (`XeLaTeX`)

- **Động cơ bắt buộc:** Khai báo ở dòng đầu file chính:
  ```latex
  % !TeX program = xelatex
  % !TeX encoding = UTF-8
  ```
- **Font & Lề chuẩn (khổ A4 đóng gáy):**
  ```latex
  \usepackage{fontspec}
  \setmainfont{Times New Roman}
  \setmonofont{Consolas}[Scale=0.92]
  \usepackage[left=3cm,right=2cm,top=2.5cm,bottom=2.5cm]{geometry}
  ```
- **Kiểm soát ngắt dòng & trang:**
  - Chống dòng mồ côi/góa phụ: `\widowpenalty=10000` và `\clubpenalty=10000`.
  - Dấu nối không ngắt dòng `~`: dùng trước mọi tham chiếu (`Hình~\ref{...}`, `Bảng~\ref{...}`, `Chương~\ref{...}`, `Mục~\ref{...}`, `Phương trình~(\ref{...})`), giữa số và đơn vị (`15~ms`, `30~FPS`, `128~chiều`), và sau danh xưng học thuật (`ThS.~Nguyễn Văn A`).
  - Dấu ngoặc kép chuẩn LaTeX: `` ``thuật ngữ'' `` (không dùng `"..."`).
  - Phân biệt 3 dấu gạch: `-` (nối từ ghép), `--` (khoảng số: `trang 10--15`, `2025--2026`), `---` (gạch ngang ngắt ý).

---

## 3. Công Thức Toán Học, Ký Hiệu & Thuật Toán

- **Nhất quán ký hiệu:** Mọi biến/toán tử dùng thống nhất xuyên suốt các chương; biến và tham số trong văn xuôi đặt trong `$...$` (vd: `$T = 30$`, `$\alpha = 0.4$`).
- **Giải thích ký hiệu bắt buộc:** Ngay sau mỗi phương trình đánh số (`equation`), liệt kê đầy đủ ý nghĩa từng ký hiệu bằng cụm *"trong đó: ..."* (hoặc *"với ..."*).
- **Thuật toán thay cho chép mã nguồn thô:**
  - Trong thân bài, ưu tiên trình bày bằng **mã giả (`algorithm` + `algpseudocode`)** hoặc **sơ đồ khối** để làm rõ logic khoa học.
  - Nếu cần trích đoạn mã nguồn ngắn (`<= 40` dòng), dùng `listings` (`captionpos=b`) bọc trong `\begin{minipage}{\linewidth} ... \end{minipage}` để không bị xé khung qua trang. Mã nguồn dài đưa vào **Phụ lục**.

---

## 4. Bảng Biểu, Hình Ảnh & Đồ Thị Khoa Học

### 4.1. Vị trí tiêu đề (`\caption`) bắt buộc
- **Bảng (`table`):** `\caption{...}\label{tab:...}` đặt **Ở TRÊN** `tabular` / `tabularx`.
- **Hình ảnh & Biểu đồ (`figure`):** `\caption{...}\label{fig:...}` đặt **Ở DƯỚI** `\includegraphics` hoặc môi trường `tikzpicture`.
- **Mã nguồn (`lstlisting`):** Đặt **Ở DƯỚI** (`captionpos=b`).

### 4.2. Chuẩn bảng `booktabs`
- Tuyệt đối **không kẻ đường dọc (`|`)**; chỉ dùng `\toprule`, `\midrule`, `\bottomrule` (và `\cmidrule` khi gộp cột).
- Căn **Trái** (`l`/`X`) cho chữ, căn **Phải** (`r`/`S`) cho số liệu, căn **Giữa** (`c`) cho mã/trạng thái ngắn.
- Khóa vị trí bảng/hình quan trọng bằng `[H]` (`\usepackage{float}`) để tránh trôi tự do gây khoảng trắng lớn.

### 4.3. Đồ họa & Ảnh chụp
- Sơ đồ kiến trúc và biểu đồ thực nghiệm ưu tiên định dạng **vector** (`.pdf`, `TikZ`, `pgfplots`) để không vỡ nét khi in.
- Ảnh chụp màn hình thực nghiệm phải cắt bỏ hoàn toàn thanh tác vụ/viền thừa của hệ điều hành, giữ nguyên tỉ lệ khung hình (`width=0.85\linewidth`).

---

## 5. Từ Viết Tắt & Tài Liệu Tham Khảo (`BibTeX`)

- **Từ viết tắt:** Sắp xếp theo thứ tự bảng chữ cái **A → Z**. Trong nội văn, lần đầu xuất hiện phải viết đủ `Tên đầy đủ (Viết tắt)`, từ lần sau dùng dạng viết tắt.
- **Tài liệu tham khảo:**
  - Quản lý tách riêng bằng file `.bib` (`\bibliographystyle{IEEEtran}`), ưu tiên bài báo khoa học bình duyệt (*peer-reviewed*), giáo trình, chuẩn kỹ thuật chính thống.
  - **Nguyên tắc 1–1:** Mọi tài liệu liệt kê trong danh mục đều phải được trích dẫn trong nội dung bằng `\cite{key}` và ngược lại.

---

## 6. Quy Trình Xác Minh Đầu Ra

Sau mỗi lần chỉnh sửa tài liệu `.tex`, bắt buộc kiểm tra theo 2 bước:
1. **Biên dịch đầy đủ liên kết:**
   - Nếu không có `.bib`: chạy `xelatex -interaction=nonstopmode <main>.tex` **2 lượt**.
   - Nếu có `.bib`: chạy `xelatex` → `bibtex` → `xelatex` → `xelatex`.
   - Đảm bảo mã thoát `0`, không còn cảnh báo `undefined references` / `??` trong file `.log`.
2. **Kiểm tra trực quan file PDF xuất ra:**
   - Rà soát các trang vừa sửa để xác nhận: không mất dấu tiếng Việt, bảng không tràn lề (`Overfull \hbox`), caption bảng ở trên / hình ở dưới, không bị xé khung hoặc trang trống bất thường.
