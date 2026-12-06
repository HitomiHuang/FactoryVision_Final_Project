# Stage 3 · Object Detection

負責人為邱允柔（C）。先把課程的 YOLO 標註整理成 Ultralytics 能讀取的目錄，再訓練並評估 detector。

## 1. 安裝環境

從正式提交目錄（`Team05_Stage3/`）開啟 PowerShell。使用 Python 3.12 以上。  
以下先安裝 CPU 版 PyTorch，使用相容的 NVIDIA GPU 時，可把安裝 URL 末尾的 `cpu` 改為 `cu118`。

```powershell
cd Team05_Stage3
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -m pip check
New-Item -ItemType Directory -Force -Path "../data/ultralytics_config" | Out-Null
$env:YOLO_CONFIG_DIR = (Resolve-Path "../data/ultralytics_config").Path
& $py -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

`YOLO_CONFIG_DIR` 將 Ultralytics 的設定存到專案的 `data/`。最後一行會顯示套件版本和 CUDA 是否可用。以下指令都在同一個 PowerShell 視窗、同一個 Stage 資料夾執行。

### 本機實際驗證的環境

下表列出訓練環境（WSL2 GPU）以及成果重現驗證環境（Windows Server，CPU）。

| 項目 | 訓練環境 | 重現驗證環境 |
|---|---|---|
| 作業環境 | WSL2 Ubuntu 24.04.5 LTS | Windows Server 2025 Standard |
| Python | 3.12.2（pyenv 編譯） | 3.13.12（miniconda3） |
| torch | 2.7.1+cu118 | 2.15.0+cpu |
| torchvision | 0.22.1+cu118 | 0.29.2+cpu |
| ultralytics | 8.3.239 | 8.3.239 |
| GPU | NVIDIA GeForce RTX 3050 4GB，驅動 555.97 | 無（CPU 推論） |
| 備註 | 訓練與選模在此環境執行 | evaluate.py / visualize.py / make_report.py 均驗證通過 |

`requirements.txt` 以 torch==2.7.1 / torchvision==0.22.1 為指定版本（與訓練環境一致）；  
Windows 重現驗證使用的是**既有**開發環境（已安裝 torch==2.15.0 / torchvision==0.29.2），  
在該環境執行 `pip check` 顯示無破損依賴（並非全新乾淨安裝的驗證）。  
若要完全重現版本，請按 requirements.txt 安裝；若已有較新版本且 `pip check` 通過，可直接使用。  
建議使用 **Python 3.12**；Python 3.13 可運作但並非測試目標版本。

**注意**：某些 Windows 版本（Smart App Control 啟用時）會因 DLL 簽章問題封鎖 PyTorch，  
此時建議改用 WSL2 或 Anaconda 環境，而非 venv。

### 影像 Preprocessing

Ultralytics 預設 letterbox resize（維持長寬比，補灰邊至 320×320）→ 歸一化至 `[0, 1]`。  
訓練時啟用 mosaic、隨機翻轉、HSV augmentation；close_mosaic=10 在最後 10 epoch 關閉 mosaic augmentation（其他 augmentation 仍可能繼續啟用）。  
推論時僅 letterbox resize + 歸一化，不套用 augmentation。

## 2. 取得課程資料

從課程提供的下載來源取得 FactoryVision Public Dataset，解壓後把 `STUDENT_PUBLIC/` 放到  
`Team05_Stage3` 同層或其他位置，將 `$root` 設為實際的 `STUDENT_PUBLIC` 目錄。

```powershell
$root = "../FactoryVision_DataSet/STUDENT_PUBLIC"
```

這個 Stage 使用 `detection/{train,validation}/`。沿用官方的 train 和 validation 分割，  
訓練只使用 train。  

**資料集重疊說明**：官方分割中，`train/TRN_0504.png` 與 `validation/VAL_0101.png` 為像素完全相同的影像  
（SHA-256：7fcda1f08e9dd14693551fe2dca3a4565ecef38f1d5d106c227a99a92293de1e）；  
兩份 YOLO 標註的框座標略有不同，此差異存在於官方原始資料中，非本專案複製或轉換所致。  
保留原始分割不作修改。詳見 [results/dataset_audit.json](results/dataset_audit.json)。

## 3. 先整理 YOLO 資料

```powershell
& $py src/prepare_yolo.py --data_root $root --out_dir ../data/factoryvision_yolo
```

程式核對類別順序和影像、標註的配對，從原始的 `labels_yolo/` 複製標註到新資料夾的 `labels/`，  
並保留原始資料與切分。輸出位置為 `../data/factoryvision_yolo/`，  
內含 `data.yaml`、`images/{train,validation}` 和 `labels/{train,validation}`。  
再跑一次會驗證已整理的檔案。  
使用課程資料應看到 train 1,260 張、2,924 個框，validation 270 張、641 個框。

## 4. 開始訓練與選模

實驗由 `D1` 起編號。`src/train.py` 會先呼叫 `prepare_yolo.py` 的 `prepare_dataset` 核對整理好的資料，  
再把 `../data/factoryvision_yolo/data.yaml` 傳給 Ultralytics 的 `train(data=...)`，  
從公開 pretrained 權重自行訓練，seed 固定 `42`、`deterministic=True`。

```powershell
& $py src/train.py --data_root $root --exp D1 --weights yolov8n.pt --epochs 100 --batch_size 16 --input_size 320
```

預設值：`--weights yolov8n.pt`、`--epochs 100`、`--batch_size 16`（訓練 batch size）、  
`--lr 0.01`、`--weight_decay 0.0005`、`--input_size 320`（須為 32 的倍數）、`--num_workers 0`。  
Ultralytics 的訓練輸出放在 `runs/D1/`，不進 git。

**選模說明**：團隊以 validation **mAP@0.5** 選最佳 epoch，非 Ultralytics 預設的 mAP@0.5:0.95。  
程式固定 `save_period=1` 保留每個 epoch 的權重，從 `results.csv` 的 `metrics/mAP50(B)` 取最高值，  
同分取較早的 epoch，複製成 `checkpoints/D1.pt`，再呼叫 `strip_optimizer`  
（checkpoint 從 ~17.6 MB 壓縮至 5.93 MB）。  
選模過程寫進 `results/D1_train.json`，訓練曲線為 `results/D1_curves.png`。  
確認要交的實驗後，把對應的 `checkpoints/D1.pt` 複製成 `stage3_model.pt`。

**mAP 說明**：Ultralytics 訓練期 val 以 conf≈0.001 為下限計算 PR 曲線，本模型訓練最高 mAP@0.5=0.7670。  
正式 `evaluate.py` 以 `config.json` 的 conf=0.25 為評估設定，得 mAP@0.5=0.7608（差異 0.006）。  
標準 conf=0.001 重跑亦得 mAP@0.5=0.7666，與訓練期記錄吻合。

## 5. 產生評估圖與失敗案例

將 detector、pretrained 權重來源、輸入尺寸、confidence threshold 和 NMS IoU 填進 `config.json`，再跑：

```powershell
& $py src/evaluate.py --data_root $root --checkpoint stage3_model.pt --exp D1 --device cpu
& $py src/visualize.py --data_root $root --exp D1
```

`src/evaluate.py` 跑 Ultralytics validation 並寫出 `results/D1.json`，  
內含 Precision（best-F1 operating point）、Recall（best-F1 operating point）、mAP@0.5、  
參數量、checkpoint 大小與實測推論時間（batch=1，暖機 10 次，計時 100 次，含 NMS，不含讀檔）。

`src/visualize.py` 寫出：
- `results/vis/val_01.png`–`val_10.png`：GT（綠）vs Prediction（紅）對照圖。
- `results/failure/`：最多五個 FP、FN 或 LOC（定位不準）案例。
- `results/D1_visualization.json`：案例記錄與 confidence 門檻掃描（micro P/R）。

**指標區分**：`D1.json` 的 P/R 來自 Ultralytics `box.mp`/`box.mr`，為各類別最佳 F1 operating point  
下的 Macro P/R，不等同於固定 conf=0.25 的 P/R；visualization JSON 的 P/R 為  
固定門檻下的 micro P/R（合計全部框 TP/FP/FN），兩者定義不同，不可直接比較。

## 6. 生成 PDF 報告

```powershell
& $py src/make_report.py
```

輸出：`stage3_report.pdf`（依賴 `results/D1.json`、`results/D1_visualization.json`、  
`results/extra_audit_data.json`、`results/mAP_conf_comparison.json`）。  
需要 Microsoft JhengHei 字型；若無此字型，文字仍可顯示但中文可能使用備用字型。
