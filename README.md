# Whale and Dolphin Bounding Box Detection

本專案使用 **Faster R-CNN ResNet-50 FPN V2** 偵測鯨魚與海豚圖片中的目標區域，並分別訓練兩個物件偵測模型：

- `backfin`：偵測背鰭區域
- `fullbody`：偵測完整身體區域

模型訓練完成後，推論程式會針對 train 與 test 圖片產生 Bounding Box，並輸出 CSV 檔案與視覺化結果。

---

## Project Structure

```text
.
├── train.py
├── inference.py
├── fullbody_annotations.csv
├── backfin_annotations.csv
├── faster_rcnn_backfin_weights/
│   ├── best_model.pth
│   └── latest_model.pth
├── faster_rcnn_fullbody_weights/
│   ├── best_model.pth
│   └── latest_model.pth
└── inference_results/
    ├── train_backfin/
    ├── train_fullbody/
    ├── test_backfin/
    └── test_fullbody/
```

## Environment

建議使用 Python 3.10 以上版本。

安裝必要套件：

```bash
pip install torch torchvision
pip install opencv-python
pip install pandas numpy tqdm
pip install albumentations
```

若使用 GPU，請確認 CUDA 與 PyTorch 版本相容。

檢查 GPU 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Dataset

圖片資料夾預設位置：

```text
/disk2/ccchen/DL_CV_class/final_project/happy-whale-and-dolphin/train_images
/disk2/ccchen/DL_CV_class/final_project/happy-whale-and-dolphin/test_images
```

標註檔案：

```text
fullbody_annotations.csv
backfin_annotations.csv
```

CSV 需要包含以下欄位：

| Column | Description |
|---|---|
| `filename` | 圖片檔名 |
| `x` | Bounding Box 左上角 x 座標 |
| `y` | Bounding Box 左上角 y 座標 |
| `w` | Bounding Box 寬度 |
| `h` | Bounding Box 高度 |

Bounding Box 格式為：

```text
[x, y, width, height]
```

訓練時會自動轉換成 Faster R-CNN 使用的格式：

```text
[x_min, y_min, x_max, y_max]
```

## Training

訓練程式一次只會訓練一種任務。

在 `train.py` 中修改：

```python
TARGET_TASK = "backfin"
```

可用選項：

```python
TARGET_TASK = "backfin"
```

或：

```python
TARGET_TASK = "fullbody"
```

執行訓練：

```bash
python train.py
```

若要放在背景執行：

```bash
nohup python train.py > train_backfin.log 2>&1 &
```

查看訓練進度：

```bash
tail -f train_backfin.log
```

## Training Configuration

預設訓練參數：

| Parameter | Value |
|---|---|
| Batch Size | `2` |
| Epochs | `50` |
| Learning Rate | `1e-4` |
| Image Size | `800 × 800` |
| Early Stopping Patience | `10` |
| Number of Classes | `2` |
| Optimizer | `AdamW` |
| Scheduler | `OneCycleLR` |
| EMA Decay | `0.999` |

類別設定：

```text
0: background
1: target
```

由於 `backfin` 與 `fullbody` 是分開訓練，因此每個模型都只需要辨識一種目標區域。

## Training Features

訓練程式包含以下功能：

- Faster R-CNN ResNet-50 FPN V2
- COCO 預訓練權重
- 自訂 Anchor Size
- AMP 混合精度訓練
- EMA 權重平滑
- Gradient Clipping
- OneCycleLR Scheduler
- Early Stopping
- Train / Validation Split
- 每個 Epoch 儲存最新模型
- 自動儲存最佳模型

## Saved Weights

訓練 `backfin` 時，權重會儲存在：

```text
faster_rcnn_backfin_weights/
├── best_model.pth
└── latest_model.pth
```

訓練 `fullbody` 時，權重會儲存在：

```text
faster_rcnn_fullbody_weights/
├── best_model.pth
└── latest_model.pth
```

檔案用途：

| File | Description |
|---|---|
| `best_model.pth` | Validation Precision 最高的模型 |
| `latest_model.pth` | 最後一個 Epoch 的 EMA 模型 |

## Inference

確認以下權重檔案存在：

```text
faster_rcnn_backfin_weights/best_model.pth
faster_rcnn_fullbody_weights/best_model.pth
```

執行推論：

```bash
python inference.py
```

推論程式會依序執行四種組合：

| Task | Model | Images |
|---|---|---|
| `train_backfin` | Backfin Model | Train Images |
| `train_fullbody` | Fullbody Model | Train Images |
| `test_backfin` | Backfin Model | Test Images |
| `test_fullbody` | Fullbody Model | Test Images |

每張圖片只會保留 Confidence 最高的 Bounding Box。

## Inference Output

推論結果會儲存在：

```text
inference_results/
├── train_backfin/
│   ├── train_backfin_results.csv
│   └── visualizations/
├── train_fullbody/
│   ├── train_fullbody_results.csv
│   └── visualizations/
├── test_backfin/
│   ├── test_backfin_results.csv
│   └── visualizations/
└── test_fullbody/
    ├── test_fullbody_results.csv
    └── visualizations/
```

CSV 輸出格式：

| Column | Description |
|---|---|
| `image_name` | 圖片檔名 |
| `width` | 原始圖片寬度 |
| `height` | 原始圖片高度 |
| `bbox` | 預測 Bounding Box |
| `conf` | Confidence Score |

其中 `bbox` 格式為：

```text
[x, y, width, height]
```

範例：

```text
[1183.57, 580.50, 1457.97, 1413.99]
```

## Confidence Threshold

推論預設 Confidence Threshold：

```python
CONFIDENCE_THRESHOLD = 0.05
```

若模型產生太多低品質預測，可以提高門檻，例如：

```python
CONFIDENCE_THRESHOLD = 0.20
```

若部分圖片完全沒有預測框，可以降低門檻，例如：

```python
CONFIDENCE_THRESHOLD = 0.01
```

## Image Preprocessing

訓練與推論時，圖片都會經過以下處理：

1. 將最長邊縮放至 `800`
2. 使用 Padding 補成 `800 × 800`
3. 將圖片數值轉為 `0 ~ 1`
4. 轉換成 PyTorch Tensor

推論完成後，程式會將 Bounding Box 從 `800 × 800` 座標還原成原始圖片座標。

## Visualization

每張推論圖片都會產生視覺化結果：

- 綠色框：預測 Bounding Box
- 紅色文字：Confidence Score

範例路徑：

```text
inference_results/test_backfin/visualizations/
```

## Notes

- `backfin` 與 `fullbody` 必須分別執行一次訓練。
- 訓練與推論時使用的 Anchor Size 必須保持一致。
- 推論程式只保留每張圖片信心度最高的框。
- 如果 GPU 記憶體不足，可以降低 `BATCH_SIZE` 或 `IMAGE_SIZE`。
- 如果只需要 CSV，不需要視覺化圖片，可以移除 `cv2.imwrite()` 以減少硬碟用量。
