import os
import cv2
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator

# ========================= 設定區 =========================
# 模型權重路徑 (請確認路徑是否與你儲存的名稱一致)
BACKFIN_WEIGHTS = "faster_rcnn_backfin_weights/best_model.pth"
FULLBODY_WEIGHTS = "faster_rcnn_fullbody_weights/best_model.pth"

# 影像資料夾路徑
TRAIN_IMG_DIR = "/disk2/ccchen/DL_CV_class/final_project/happy-whale-and-dolphin/train_images"
TEST_IMG_DIR = "/disk2/ccchen/DL_CV_class/final_project/happy-whale-and-dolphin/test_images"

# 輸出主資料夾
OUTPUT_BASE_DIR = "inference_results"

# 🎯 推論參數調整
CONFIDENCE_THRESHOLD = 0.05  # 信心度門檻降至 0.05
IMAGE_SIZE = 800
NUM_CLASSES = 2              # 0: background, 1: target

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================

def get_inference_transforms():
    """與 Training (訓練) Validation (驗證) 完全相同的轉換邏輯"""
    return A.Compose([
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.ToFloat(max_value=255.0),
        ToTensorV2()
    ])

def inverse_transform_boxes(boxes, orig_h, orig_w, target_size=800):
    """
    將 800x800 (帶 Padding) 上的預測框，還原回原始圖片的真實坐標
    """
    scale = target_size / max(orig_h, orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
    
    # 計算 Albumentations PadIfNeeded(position='center') 補上的黑邊大小
    pad_y = (target_size - new_h) // 2
    pad_x = (target_size - new_w) // 2

    inv_boxes = []
    for box in boxes:
        xmin, ymin, xmax, ymax = box
        
        # 扣除黑邊並除以縮放比例
        orig_xmin = (xmin - pad_x) / scale
        orig_ymin = (ymin - pad_y) / scale
        orig_xmax = (xmax - pad_x) / scale
        orig_ymax = (ymax - pad_y) / scale

        # 確保坐標沒有超出原始圖片邊界
        orig_xmin = max(0, min(orig_w, orig_xmin))
        orig_xmax = max(0, min(orig_w, orig_xmax))
        orig_ymin = max(0, min(orig_h, orig_ymin))
        orig_ymax = max(0, min(orig_h, orig_ymax))

        inv_boxes.append([orig_xmin, orig_ymin, orig_xmax, orig_ymax])
        
    return inv_boxes

def load_model(weights_path):
    """載入指定的模型權重"""
    anchor_sizes = ((16,), (32,), (64,), (128,), (256,))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE)
    model.rpn.anchor_generator = anchor_generator

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def run_inference(model, img_dir, output_folder_name):
    """執行推論並輸出 CSV 與視覺化圖片"""
    print(f"\n🚀 開始處理: {output_folder_name}")
    
    output_dir = os.path.join(OUTPUT_BASE_DIR, output_folder_name)
    vis_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    
    transform = get_inference_transforms()
    results = []
    
    image_names = os.listdir(img_dir)
    
    with torch.no_grad():
        for img_name in tqdm(image_names):
            img_path = os.path.join(img_dir, img_name)
            
            # 1. 讀取圖片
            image_bgr = cv2.imread(img_path)
            if image_bgr is None:
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = image_rgb.shape[:2]
            
            # 2. 前處理 (轉換成 Tensor)
            transformed = transform(image=image_rgb)
            img_tensor = transformed["image"].to(device).unsqueeze(0)
            
            # 3. Model (模型) 推論
            prediction = model(img_tensor)[0]
            
            boxes = prediction["boxes"].cpu().numpy()
            scores = prediction["scores"].cpu().numpy()
            
            # 4. 篩選大於門檻值的框
            keep_idx = scores >= CONFIDENCE_THRESHOLD
            valid_boxes = boxes[keep_idx]
            valid_scores = scores[keep_idx]
            
            # 🎯 5. 核心修改：只取 Confidence (信心度) 最高的 1 個 Bounding Box (邊界框)
            if len(valid_scores) > 0:
                best_idx = np.argmax(valid_scores)
                # 使用切片 [best_idx:best_idx+1] 保持 Numpy 陣列的 2D 維度形狀
                valid_boxes = valid_boxes[best_idx:best_idx+1]
                valid_scores = valid_scores[best_idx:best_idx+1]
            
            # 還原坐標
            orig_boxes = inverse_transform_boxes(valid_boxes, orig_h, orig_w, IMAGE_SIZE)
            
            # 6. 繪製並儲存視覺化圖片
            vis_img = image_bgr.copy()
            
            if len(orig_boxes) == 0:
                # 紀錄無預測結果的空行
                results.append({
                    "image_name": img_name,
                    "width": orig_w,
                    "height": orig_h,
                    "bbox": "",
                    "conf": ""
                })
            else:
                # 這裡迴圈最多只會跑 1 次，因為前面已經限制數量了
                for box, score in zip(orig_boxes, valid_scores):
                    xmin, ymin, xmax, ymax = box
                    
                    # 轉換為 [x, y, w, h] 格式存入 CSV
                    w_box = xmax - xmin
                    h_box = ymax - ymin
                    bbox_str = f"[{xmin:.2f}, {ymin:.2f}, {w_box:.2f}, {h_box:.2f}]"
                    
                    results.append({
                        "image_name": img_name,
                        "width": orig_w,
                        "height": orig_h,
                        "bbox": bbox_str,
                        "conf": f"{score:.4f}"
                    })
                    
                    # 繪製 Bounding Box (邊界框) (綠色, 粗細2)
                    cv2.rectangle(vis_img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
                    # 繪製 Confidence (信心度) 文字 (紅色)
                    cv2.putText(vis_img, f"{score:.2f}", (int(xmin), int(max(ymin - 5, 0))), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 儲存視覺化圖片
            vis_save_path = os.path.join(vis_dir, img_name)
            cv2.imwrite(vis_save_path, vis_img)

    # 7. 儲存 CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, f"{output_folder_name}_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ CSV 儲存於: {csv_path}")


def main():
    # 建立四種推論組合
    tasks = [
        {"name": "train_backfin", "weights": BACKFIN_WEIGHTS, "img_dir": TRAIN_IMG_DIR},
        {"name": "train_fullbody", "weights": FULLBODY_WEIGHTS, "img_dir": TRAIN_IMG_DIR},
        {"name": "test_backfin", "weights": BACKFIN_WEIGHTS, "img_dir": TEST_IMG_DIR},
        {"name": "test_fullbody", "weights": FULLBODY_WEIGHTS, "img_dir": TEST_IMG_DIR},
    ]

    for task in tasks:
        # 檢查權重檔案是否存在
        if not os.path.exists(task["weights"]):
            print(f"⚠️ 找不到權重檔案 {task['weights']}，跳過 {task['name']} 任務。")
            continue
            
        print(f"📦 載入模型: {task['weights']}")
        model = load_model(task["weights"])
        run_inference(model, task["img_dir"], task["name"])
        
        # 釋放 GPU 記憶體，避免連續推論導致 OOM
        del model
        torch.cuda.empty_cache()

    print("\n🎉 所有 Inference (推論) 任務處理完畢！")

if __name__ == "__main__":
    main()