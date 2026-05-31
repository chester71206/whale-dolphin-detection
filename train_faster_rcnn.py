import os
import random
import cv2
import copy
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler  # 🚀 AMP

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import box_iou

# ========================= 設定區 =========================

# 💡 任務切換：在這裡指定你要訓練哪個部位 ("fullbody" 或 "backfin")
TARGET_TASK = "backfin"  

FULLBODY_CSV = "/disk2/ccchen/DL_CV_class/final_project/fullbody_annotations.csv"
BACKFIN_CSV  = "/disk2/ccchen/DL_CV_class/final_project/backfin_annotations.csv"
TRAIN_DIR    = "/disk2/ccchen/DL_CV_class/final_project/happy-whale-and-dolphin/train_images"

# 動態決定當前要使用的 CSV 檔案
CURRENT_CSV = FULLBODY_CSV if TARGET_TASK == "fullbody" else BACKFIN_CSV

# 動態調整儲存路徑，避免不同任務權重互相覆蓋
SAVE_DIR = f"faster_rcnn_{TARGET_TASK}_weights"
os.makedirs(SAVE_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(SAVE_DIR, "latest_model.pth")

BATCH_SIZE = 2
EPOCHS     = 50
LR         = 1e-4
PATIENCE   = 10

# 💡 修改為 2 類： background(0) + target(1)
NUM_CLASSES = 2 
IMAGE_SIZE  = 800
SEED        = 42

# =========================================================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 🛡️ SOTA EMA: 確保 Buffer 同步 & 強制上 Device
class ModelEMA:
    def __init__(self, model, decay=0.999, device=None):
        self.ema = copy.deepcopy(model).eval()
        if device:
            self.ema.to(device)
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_param, param in zip(self.ema.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)
            for ema_buf, buf in zip(self.ema.buffers(), model.buffers()):
                ema_buf.copy_(buf)

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = -float("inf")
        self.early_stop = False

    def __call__(self, metric):
        if metric > self.best_score + self.min_delta:
            self.best_score = metric
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

# 💡 修改為針對單一任務的 Dataset
class SingleClassDataset(Dataset):
    def __init__(self, csv_file, img_dir, filenames=None, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms

        df = pd.read_csv(csv_file)
        # 強制將當前目標設定為 class_id = 1
        df["class_id"] = 1

        existing_files = set(os.listdir(img_dir))
        df = df[df["filename"].isin(existing_files)]

        if filenames is not None:
            df = df[df["filename"].isin(filenames)]

        self.df = df
        self.image_data = self.df.groupby("filename")
        self.filenames = list(self.image_data.groups.keys())

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        group = self.image_data.get_group(filename)
        img_path = os.path.join(self.img_dir, filename)

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_h, img_w = image.shape[:2]

        boxes, labels = [], []
        for _, row in group.iterrows():
            x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
            # 此處已在 init 固定為 1
            class_id = int(row["class_id"]) 

            x_min, y_min = max(0, x), max(0, y)
            x_max, y_max = min(img_w, x + w), min(img_h, y + h)

            if x_max <= x_min or y_max <= y_min:
                continue
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(class_id)

        if self.transforms is not None:
            transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}
        return image, target


def get_train_transforms():
    return A.Compose([
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.RandomCrop(width=IMAGE_SIZE, height=IMAGE_SIZE, p=0.8),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.ToFloat(max_value=255.0),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.3))


def get_val_transforms():
    return A.Compose([
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.ToFloat(max_value=255.0),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def collate_fn(batch):
    return tuple(zip(*batch))

def calculate_precision(preds, targets, iou_thresh=0.5, conf_thresh=0.5):
    total_tp = 0
    total_fp = 0

    for pred, target in zip(preds, targets):
        keep = pred["scores"] > conf_thresh
        pred_boxes = pred["boxes"][keep]
        pred_labels = pred["labels"][keep]
        pred_scores = pred["scores"][keep]

        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        if len(pred_boxes) == 0:
            continue

        sort_idx = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[sort_idx]
        pred_labels = pred_labels[sort_idx]

        matched_gt = set()
        for pred_box, pred_label in zip(pred_boxes, pred_labels):
            valid_gt_indices = torch.where(gt_labels == pred_label)[0]

            if len(valid_gt_indices) == 0:
                total_fp += 1
                continue

            valid_gt_boxes = gt_boxes[valid_gt_indices]
            
            ious = box_iou(pred_box.unsqueeze(0), valid_gt_boxes).squeeze(0)
            max_iou, max_idx = ious.max(dim=0)
            gt_idx = valid_gt_indices[max_idx].item()

            if max_iou >= iou_thresh and gt_idx not in matched_gt:
                total_tp += 1
                matched_gt.add(gt_idx)
            else:
                total_fp += 1

    precision = total_tp / (total_tp + total_fp + 1e-6)
    return precision


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Ultimate Kaggle SOTA Start! Device: {device} | Task: {TARGET_TASK.upper()}\n")

    # 💡 使用 SingleClassDataset，只讀取當前任務對應的 CSV
    base_dataset = SingleClassDataset(CURRENT_CSV, TRAIN_DIR)
    all_filenames = base_dataset.filenames
    random.shuffle(all_filenames)

    train_size = int(0.8 * len(all_filenames))
    train_files = all_filenames[:train_size]
    val_files = all_filenames[train_size:]

    print(f"📦 Train Images: {len(train_files)} | Val Images: {len(val_files)}")

    train_dataset = SingleClassDataset(CURRENT_CSV, TRAIN_DIR, filenames=train_files, transforms=get_train_transforms())
    val_dataset = SingleClassDataset(CURRENT_CSV, TRAIN_DIR, filenames=val_files, transforms=get_val_transforms())

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)

    anchor_sizes = ((16,), (32,), (64,), (128,), (256,))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE)
    model.rpn.anchor_generator = anchor_generator

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.to(device)

    ema_model = ModelEMA(model, device=device)
    scaler = GradScaler()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=len(train_loader), epochs=EPOCHS, pct_start=0.05
    )
    
    early_stopping = EarlyStopping(patience=PATIENCE)

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0
        train_loop = tqdm(train_loader, desc=f"Epoch [{epoch+1:02d}/{EPOCHS}] Train")

        for images, targets in train_loop:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            
            with autocast(dtype=torch.float16):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            
            scale_before = scaler.get_scale()
            
            scaler.step(optimizer)
            scaler.update()
            
            if scale_before <= scaler.get_scale():
                scheduler.step()

            ema_model.update(model)

            total_train_loss += losses.item()
            train_loop.set_postfix(loss=f"{losses.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        assert not ema_model.ema.training, "⚠️ EMA model incorrectly in train mode!"
        ema_model.ema.eval()
        
        batch_precisions = []

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Epoch [{epoch+1:02d}/{EPOCHS}] Val  ")

            for images, targets in val_loop:
                images = [image.to(device) for image in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                preds = ema_model.ema(images)
                precision = calculate_precision(preds, targets, iou_thresh=0.5, conf_thresh=0.5)
                batch_precisions.append(precision)

                val_loop.set_postfix(P=f"{precision:.3f}")

        avg_precision = sum(batch_precisions) / len(batch_precisions) if batch_precisions else 0.0

        print(
            f"\nEpoch [{epoch+1:02d}/{EPOCHS}] "
            f"| Train Loss: {avg_train_loss:.4f} "
            f"| Val Precision: {avg_precision:.4f} "
            f"| LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        torch.save(ema_model.ema.state_dict(), LAST_MODEL_PATH)

        is_best = early_stopping(avg_precision)
        if is_best:
            torch.save(ema_model.ema.state_dict(), BEST_MODEL_PATH)
            print(f"🌟 Best model saved! (Precision: {avg_precision:.4f})")

        if early_stopping.early_stop:
            print("🛑 Early stopping triggered!")
            break

    print(f"\n🎉 Training Finished for {TARGET_TASK.upper()}!")

if __name__ == "__main__":
    main()