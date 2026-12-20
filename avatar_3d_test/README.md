# VSL 3D Avatar Lab — Sandbox thử nghiệm Ngôn ngữ Ký hiệu 3D

Thư mục độc lập dùng để **thử nghiệm, khám phá và đánh giá khả thi** việc xây dựng mô-đun **Văn bản → Ngôn ngữ Ký hiệu 3D (kiểu vivo CCL24)** ghép nối với hệ thống **KLTN 1.1**, **không chỉnh sửa bất kỳ tệp nào** của mã nguồn gốc `KLTN_1.1`.

---

## 1. Khởi chạy nhanh (2 chế độ)

### Chế độ A — **2 Cửa sổ song song thời gian thực (KLTN 1.1 + Nhân vật 3D bắt chước)** *(Khuyên dùng)*
Mở **1 webcam duy nhất**, chạy `DynamicKeypointExtractor` đúng 1 lần mỗi frame:
- **Cửa sổ 1 (OpenCV):** Nhận diện 2 nhánh của `KLTN 1.1` (nhánh tay 146 chiều + nhánh lắc đầu 12 chiều).
- **Cửa sổ 2 (Edge/Chrome `--app` không thanh địa chỉ):** Nhân vật `Seed-san.vrm` / **Khung xương 3D** bắt chước toàn bộ tay, ngón tay, đầu và biểu cảm mặt thời gian thực kèm bảng kết quả nhận diện.

```powershell
python D:\vscode\code\KLTN_1.1\avatar_3d_test\run_dual_window.py
```

Tùy chọn hữu ích:
- `--cam 0`: chuyển về camera 0 (mặc định **`--cam 1`** là webcam laptop `USB2.0 HD UVC WebCam`, tránh `cam 0` là `Iriun Webcam`).
- `--video <duong_dan.mp4>`: chạy thử bằng file video thay vì webcam.
- `--no-face`: tắt FaceMesh để đạt FPS CPU cao nhất (vẫn giữ lắc/gật đầu từ Pose).
- `--no-mirror`: mặc định tắt soi gương (chuyển sang khớp giải phẫu 1:1; cũng có nút **Soi gương** ngay trên Cửa sổ 2 hoặc phím **`M`** trên Cửa sổ 1).
- `--port 8022`: đổi cổng nếu cổng `8011` đang bận.
- Phím tắt trên Cửa sổ 1: **`V`** đổi nhanh camera `0 ⇄ 1` · **`M`** đổi soi gương/1:1 · **`C`** xóa lịch sử · **`Q` / `ESC`** thoát.

### Chế độ B — Studio thử nghiệm dịch Text → 3D (Tab 1–4)
Mở PowerShell và chạy:

```powershell
python D:\vscode\code\KLTN_1.1\avatar_3d_test\server.py
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8010**

*(Có thể đổi cổng bằng `--port 8020` nếu cổng 8010 đang bận.)*

---

## 2. Cấu trúc thư mục

| Tệp / Thư mục | Vai trò |
|---|---|
| `static/models/Seed-san.vrm` | Mô hình người 3D chuẩn **VRM 1.0 (CC0)** của VRM Consortium (~10.9 MB, chạy 100% cục bộ). |
| `vsl_text_to_gloss.py` | Tầng 1 kiểu vivo: chuyển **Văn bản tiếng Việt → chuỗi Gloss NNKH + thẻ nét mặt NMM** (`SHAKE`, `BROW_UP`, `BROW_DOWN`, `SMILE`, `SAD`, `NOD`) + tự động **đánh vần 29 chữ cái** cho từ ngoài từ điển (OOV) + ước lượng khẩu hình nguyên âm (`aa`, `ih`, `ou`, `ee`, `oh`). |
| `procedural_vsl_clips.py` | Sinh **29 clip động tác chuẩn** (20 từ vựng cốt lõi KLTN 1.1 + số đếm `1–9`) theo đúng hệ trục xương chuẩn hóa VRM 1.0. |
| `extract_video_motion.py` | Bộ retarget **MediaPipe Holistic (`poseWorldLandmarks` + Hands + FaceMesh) → Quaternion VRM 1.0** kèm làm mượt Gaussian và tự cắt khoảng lặng đầu/cuối. Đã trích sẵn **29/29 chữ cái tiếng Việt** từ video QIPEDC. |
| `motion_clips/` | Kho 58 clip JSON chia theo 4 nhóm: `words/` (20), `numbers/` (9), `alphabet/` (29 video thật QIPEDC), `custom/` (clip do bạn tự trích/tạo). |
| `server.py` | Backend FastAPI cung cấp API catalog, dịch câu, tải video MP4 trích xuất 3D, lưu pose tùy chỉnh và WebSocket `/ws/webcam`. |
| `static/` | Giao diện Studio 3D (`Three.js` + `@pixiv/three-vrm` v3.3.3, khung xương Debug 3D, SLERP Motion Blender). |
| `test_sandbox.py` | Bộ kiểm thử tự động kiểm tra tính toàn vẹn VRM, 58 clip, dịch câu VSL và toàn bộ API. |

---

## 3. Hướng dẫn khám phá 4 tab trên giao diện

1. **Tab 1 — Dịch Text → 3D (vivo Pipeline):**
   - Nhấn thử 6 câu mẫu có sẵn (đặc biệt: *"Tôi không muốn"* vs *"Tôi không hiểu"* để thấy điểm nhấn **lắc đầu phủ định NMM** đối xứng với KLTN 1.1, *"Bạn cần giúp đỡ không?"* để thấy nhướng mày `BROW_UP`, *"Tên tôi là An"* để thấy OOV tự đánh vần `chu_a → chu_n`).
   - Đổi qua lại giữa **NNKH tự nhiên (VSL)** và **Trật tự tiếng Việt** để thấy khác biệt cú pháp.
   - Kéo thanh **SLERP Blend** từ `0.00s` (nhảy giật cục) lên `0.24s–0.36s` (chuyển tiếp mượt bằng nội suy Quaternion) để cảm nhận trực tiếp thuật toán hòa trộn động tác của vivo CCL24.

2. **Tab 2 — Kho Động Tác (58+ Clip):**
   - Lọc riêng **29 Chữ QIPEDC** để xem chuyển động trích thật từ video Bộ GD&ĐT bằng MediaPipe Holistic và so sánh độ mượt/sai số chiều sâu với các clip **Procedural**.
   - Bật thêm nút **Khung xương Debug** ở góc dưới màn hình 3D để quan sát toàn bộ hệ khớp xương & ngón tay bên trong Avatar.

3. **Tab 3 — Video / Webcam → 3D Lab:**
   - **Webcam Live Mirror:** Đưa tay trước webcam để lái trực tiếp nhân vật 3D thời gian thực.
   - **Tải video MP4/WebM (1–8 giây):** Kiểm nghiệm tốc độ & chất lượng tạo kho động tác mới từ video thường mà không cần bộ đồ motion-capture.

4. **Tab 4 — Khớp & NMM Inspector:**
   - Tự kéo từng khớp cánh tay, cổ tay, 5 ngón tay, góc đầu và biểu cảm khuôn mặt (`happy`, `angry`, `sad`, `surprised`, `aa`, `oh`).
   - Lưu thẳng thành clip tùy chỉnh vào `motion_clips/custom/` hoặc copy Pose JSON.

---

## 4. Tái tạo dữ liệu (tùy chọn)

```powershell
# Tái sinh 29 clip từ vựng & số đếm KLTN 1.1
python D:\vscode\code\KLTN_1.1\avatar_3d_test\procedural_vsl_clips.py

# Trích xuất lại 29 chữ cái từ video QIPEDC (đọc từ KLTN_1.2)
python D:\vscode\code\KLTN_1.1\avatar_3d_test\extract_video_motion.py --build-qipedc-alphabet

# Chạy kiểm thử toàn vẹn sandbox
python D:\vscode\code\KLTN_1.1\avatar_3d_test\test_sandbox.py
```

*(Lưu ý: Trình duyệt cần kết nối Internet lần đầu để tải thư viện ES module `three` và `@pixiv/three-vrm` từ CDN `cdn.jsdelivr.net`; mô hình 3D `Seed-san.vrm` và toàn bộ 58 clip JSON đều nằm 100% cục bộ.)*
