# Hướng dẫn thuê & chạy DrugHash (`06-drughash`) trên máy GPU $\ge 24\text{ GB}$

Script [train_24gb.py](train_24gb.py) gom toàn bộ các giai đoạn (`a3`, `B`, `C1`, `C2`) vào **1 lệnh duy nhất**, giữ nguyên cấu hình gốc `batch_size=48, update_freq=1`, tự kiểm tra hash hợp đồng, tự tạo dữ liệu biến thể cho `C1`/`C2`, tự **resume từ `checkpoint_last.pt`** nếu phiên thuê GPU bị ngắt giữa chừng, tự chấm điểm DUD-E + LIT-PCBA và xuất `summary.json` đúng chuẩn `validate_submission.py`.

---

## 1. Checklist chọn máy GPU thuê (Vast.ai / RunPod / Lambda / SSH)

| Hạng mục | Yêu cầu khuyến nghị |
|---|---|
| **GPU** | **1 $\times$ GPU $\ge 40\text{ GB}$ VRAM** (RTX A6000 48 GB, L40/L40S 48 GB, hoặc A100 40/80 GB). *(Đo thực tế trên RTX A6000 ở `batch_size=48, update_freq=1` cần **~33.0 GiB** peak VRAM; GPU 24 GB như RTX 3090 bị OOM ở `bsz=48` — chỉ chạy được qua `2 × 24 GB` DDP ở `bsz=24`/GPU.)* |
| **Docker Image / CUDA** | Chọn image PyTorch với **CUDA 12.1 hoặc 12.4 bản `-devel`** (có sẵn `nvcc`, không chọn bản `-runtime` thiếu `nvcc`, và **tránh CUDA 13.0** vì `Uni-Core` cũ không compile cờ `compute_60` trên CUDA 13.0). |
| **Ổ cứng (Disk)** | **$\ge 60\text{ GB}$** đặt tại phân vùng persistent (ví dụ `/workspace` trên RunPod/Vast) để giữ `train_no_test_af` (~6.4 GB), biến thể C1/C2 (~11.6 GB), benchmark DUD-E + LIT-PCBA, và checkpoint. |
| **CPU / RAM** | $\ge 16\text{ GB}$ RAM (`drughash.sh` dùng `--num-workers 2`). |

---

## 2. Chuẩn bị lần đầu trên máy thuê

Nên mở **`tmux`** ngay khi SSH vào máy để phiên train không bị chết khi rớt mạng:

```bash
tmux new -s drughash
cd /workspace
git clone -b sub/06-drughash https://github.com/Hoang300306/Intro2DS.git
cd Intro2DS/submissions/06-drughash/runpack
```

Đặt dữ liệu train (`train_no_test_af.zip` hoặc `train.lmdb` + `valid.lmdb`) vào `/workspace/data/` và dữ liệu chấm điểm (`DUD-E/` + `lib-pcba/`) vào `/workspace/eval_data/`.
- `mol_pre_no_h_220816.pt` và `pocket_pre_220816.pt` sẽ được tự động tải nếu chưa có trong `/workspace/data/`.
- Nếu máy thuê dùng image PyTorch sẵn có (khác phiên bản `cu130` trên Colab A1), thêm cờ `--allow-env-diff`.
- **Quan trọng**: Dùng chung **1 thư mục `--work-dir /workspace/work_06_drughash`** cho cả `a3`, `B`, `C1`, và `C2` để dùng chung đúng **1 bản build `Uni-Core`** cho mọi nhánh theo đúng yêu cầu của Lead.

---

## 3. Chạy theo đúng thứ tự các giai đoạn

### Bước 1 — Chạy `a3` (Smoke 1 epoch + Đo tốc độ 300 updates)
*(Đảm bảo GPU trống hoàn toàn trước khi chạy `a3`, vì `step5` kiểm tra GPU quiet để đo `s/step`.)*

```bash
python train_24gb.py \
  --stage a3 \
  --gpu 0 \
  --work-dir /workspace/work_06_drughash \
  --data-archive /workspace/data \
  --allow-env-diff
```

- Kiểm tra đầu ra (số đo chuẩn trên RTX A6000 48 GB với 5/5 fused kernels là **`0.52582 s/step`**, tương ứng **`41.94 GPU-giờ`** cho B và **`116.95 GPU-giờ`** tổng B + C1 + C2):
  - `/workspace/work_06_drughash/out/unicore_build.json` (`all_fused_extensions_loaded: true`)
  - `/workspace/work_06_drughash/out/A3_smoke/summary.json` (`num_updates >= 10`, `oom_count == 0`)
  - `/workspace/work_06_drughash/out/b_c_cost_estimate.json` (số đo `s/step` và giờ GPU dự kiến cho B & C).
- **Gửi kết quả `a3` lên PR/Issue cho Lead chốt chi phí trước khi chạy toàn bộ 200 epoch của B.**

### Bước 2 — Chạy `B` (`released`, 200 epochs + chấm DUD-E & LIT-PCBA)

```bash
python train_24gb.py \
  --stage B \
  --gpu 0 \
  --work-dir /workspace/work_06_drughash \
  --data-archive /workspace/data \
  --eval-data-dir /workspace/eval_data \
  --allow-env-diff \
  --sync-to-submission
```

- Nếu máy bị tắt hoặc hết giờ giữa chừng, chỉ cần **chạy lại đúng lệnh trên**: script tự thấy `checkpoint_last.pt`, tự resume từ epoch/optimizer/dataloader đang dở và tự tăng `resume_count` trong `run_state.json`.
- Nếu muốn train xong trước rồi chấm sau: thêm `--skip-eval`, sau đó chạy lại với `--eval-only --eval-data-dir /workspace/eval_data --sync-to-submission`.

### Bước 3 — Chạy `C1` và `C2` (sau khi Checkpoint B đã review/merge)

```bash
# C1: drugclip_train_ligandish (58,857 records)
python train_24gb.py \
  --stage C1 \
  --gpu 0 \
  --work-dir /workspace/work_06_drughash \
  --data-archive /workspace/data \
  --eval-data-dir /workspace/eval_data \
  --allow-env-diff \
  --sync-to-submission

# C2: drugclip_train_ligandish_matched (58,857 records)
python train_24gb.py \
  --stage C2 \
  --gpu 0 \
  --work-dir /workspace/work_06_drughash \
  --data-archive /workspace/data \
  --eval-data-dir /workspace/eval_data \
  --allow-env-diff \
  --sync-to-submission
```

---

## 4. Lệnh theo dõi trong `tmux` & kiểm tra nộp bài

- Thoát `tmux` (vẫn chạy nền): bấm `Ctrl + B`, thả ra rồi bấm `D`.
- Vào lại `tmux`: `tmux attach -t drughash`.
- Xem log train đang chạy: `tail -f /workspace/work_06_drughash/out/B_retrain_released/train.log`.
- Xem GPU & VRAM realtime: `watch -n 5 nvidia-smi`.
- Khi xong mỗi stage, nếu chưa dùng `--sync-to-submission`, copy `summary.json`, `per_target_DUDE.csv`, `per_target_PCBA.csv`, `log.txt` vào `submissions/06-drughash/<stage>/` rồi kiểm tra:

```bash
python /workspace/Intro2DS/scripts/validate_submission.py /workspace/Intro2DS/submissions/06-drughash
```
