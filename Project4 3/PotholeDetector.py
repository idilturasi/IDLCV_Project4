import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from PotHoleLib.PotHoleData import *
from PotHolEffiNetb0 import get_efficientnet_b0
from torch.utils.data import Subset
from torchvision.ops import nms
import matplotlib.patches as patches
from sklearn.metrics import precision_recall_curve, average_precision_score
import numpy as np

def compute_iou(boxA, boxB):
    # box format: [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou



class RCNN:
    def __init__(self, weights_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = get_efficientnet_b0(pretrained=False, fine_tune=False, num_classes=2)
        state_dict = torch.load(weights_path)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model = model

    def detect(self, crops, rois, iou_thresh=0.1, batch_size=32,confidence_threshold=0.7):
        all_boxes, all_scores = [], []

        with torch.no_grad():
            for i in range(0, len(crops), batch_size):
                # Remove accidental leading dimension
                batch_crops = [c.squeeze(0) if c.dim() == 4 else c for c in crops[i:i+batch_size]]
                batch = torch.stack(batch_crops).to(self.device)

                out = self.model(batch)
                probs = torch.softmax(out, dim=1)
                confidences = probs[:,1].cpu().tolist()

                all_boxes.extend(rois[i:i+batch_size])
                all_scores.extend(confidences)

        
        boxes_tensor = torch.stack(all_boxes).to(self.device).squeeze(0)
        

        scores_tensor = torch.tensor(all_scores).to(self.device)

        keep = nms(boxes_tensor, scores_tensor, iou_thresh)
        predictions = [
                    {"box": boxes_tensor[i].cpu().tolist(), "confidence": scores_tensor[i].item()}
                    for i in keep
                    if scores_tensor[i].item() > confidence_threshold
                ]
        return predictions


def draw_bboxes_detector(origin_img, boxes=None, scores=None, gt_boxes=None,
                         figsize=(8,8), save_dir="detections/val_OD.png"):
    
    fig, ax = plt.subplots(1, figsize=figsize)
    ax.imshow(origin_img)

    # Draw predicted boxes
    if boxes is not None:
        for idx, box in enumerate(boxes):
            x_min, y_min, x_max, y_max = box
            rect = patches.Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                linewidth=2,
                edgecolor='yellow',
                facecolor='none',
                linestyle='--'
            )
            ax.add_patch(rect)

            # Add confidence score if provided
            if scores is not None and idx < len(scores):
                conf = scores[idx]
                ax.text(x_min, y_min - 2, f"{conf:.2f}",
                        fontsize=8, color='yellow',
                        bbox=dict(facecolor='black', alpha=0.5, pad=1))

    # Draw ground truth boxes
    if gt_boxes is not None:
        for gt in gt_boxes:
            x_min, y_min, x_max, y_max = gt
            rect = patches.Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                linewidth=2,
                edgecolor='red',
                facecolor='none'
            )
            ax.add_patch(rect)

    plt.axis("off")
    plt.savefig(save_dir)
    plt.close(fig)

if __name__ == "__main__":
    
    
    ### Load Data ###
    train_split = 0.8
    batch_size = 4
    transform = transforms.Compose([transforms.ToTensor(),transforms.Resize((224,224))])

    ph_images = PotholeDataset()
    ph_data = OD_Dataset(transform)
    #ph_data_small = Subset(ph_data, range(100))
    generator = torch.Generator().manual_seed(22) # For reproducability
    ph_train, ph_test, ph_val = random_split(ph_data,
                                       [train_split,(1-train_split)/2,(1-train_split)/2],
                                       generator=generator)
    ph_train_images, ph_test_images, ph_val_images = random_split(ph_images,
                                       [train_split,(1-train_split)/2,(1-train_split)/2],
                                       generator=generator)

    ph_loader_train = DataLoader(ph_train, batch_size=batch_size, shuffle=True)
    ph_loader_val = DataLoader(ph_val, batch_size=batch_size, shuffle=False)
    ph_loader_test = DataLoader(ph_test, batch_size=1, shuffle=False)
    #ph_loader_test = DataLoader(ph_test, batch_size=1, shuffle=False, collate_fn=od_collate_fn)

    
    rcnn = RCNN("/zhome/f2/a/224066/Project4/models/efficientNetB0_20251127-032913.pth")
    ## Sanity Check
    crops, boxes , gt_boxes, origin_img = ph_test[0]
    plt.imshow(crops[0].permute(1, 2, 0).numpy())
    plt.savefig("crop.png")
    predictions = rcnn.detect(crops,boxes)
    pred_boxes = [p["box"] for p in predictions]
    pred_scores = [p["confidence"] for p in predictions]

    draw_bboxes_detector(origin_img,boxes=pred_boxes,gt_boxes=gt_boxes,save_dir="detections/val_OD.png")
    
    img, boxes = ph_val_images[0]
    draw_bboxes_detector(img,gt_boxes=boxes,save_dir="detections/val_gt.png")

    all_scores = []
    all_labels = []  # 1 for TP, 0 for FP
    for i, (crops, boxes , gt_boxes, origin_img) in enumerate(tqdm(ph_test, desc="Detecting")):
        predictions = rcnn.detect(crops,boxes)
        pred_boxes = [p["box"] for p in predictions]
        pred_scores = [p["confidence"] for p in predictions]
        if i%10 == 0:
            draw_bboxes_detector(origin_img,boxes=pred_boxes,scores=pred_scores,gt_boxes=gt_boxes,save_dir=f"detections/val_{i}.png")
        for box, score in zip(pred_boxes, pred_scores):
            matched = any(compute_iou(box, gt_box.tolist()) >= 0.5 for gt_box in gt_boxes)
            all_scores.append(score)
            all_labels.append(1 if matched else 0)

    # Precision–recall curve
    precision, recall, thresholds = precision_recall_curve(all_labels, all_scores)
    ap = average_precision_score(all_labels, all_scores)
    print("AP:",ap)
    plt.figure()
    plt.plot(recall, precision, marker='.')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision–Recall curve (AP={ap:.3f})')
    plt.grid(True)
    plt.savefig("PRCURVE.png")
    

    #predictions = rcnn.detect(crops=,rois=)


    # 

"""
def evaluate(rcnn, loader, iou_thresh=0.5):
    all_scores = []
    all_labels = []  # 1 for TP, 0 for FP
    total_gt = 0
    
    
    orig_img = None
    for idx, (crops, ss_boxes, gt_boxes, orig_img) in enumerate(loader):
        # = img
        # crops: list of tensors, ss_boxes: tensor, gt_boxes: tensor
        predictions = rcnn.detect(crops, ss_boxes)

        gt_boxes = gt_boxes.tolist()
        total_gt += len(gt_boxes)
        matched_gt = set()

        for pred in sorted(predictions, key=lambda x: x["confidence"], reverse=True):
            score = pred["confidence"]
            box = pred["box"]

            # Check IoU with all GT boxes
            ious = []
            #print(gt_boxes)
            for gt in gt_boxes[0]:
                #print(gt)
                ious.append(compute_iou(box, gt))
            max_iou = max(ious) if ious else 0
            if max_iou >= iou_thresh and ious.index(max_iou) not in matched_gt:
                all_scores.append(score)
                all_labels.append(1)  # TP
                matched_gt.add(ious.index(max_iou))
            else:
                all_scores.append(score)
                all_labels.append(0)  # FP
        if idx % 10 == 0:
            #orig_img, _ = phdata[idx]  # PIL image
            fig, ax = plt.subplots(1)
            ax.imshow(orig_img)

            # Draw predicted boxes
            for pred in predictions:
                x1, y1, x2, y2 = pred["box"]
                conf = pred["confidence"]
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                         linewidth=2, edgecolor='r', facecolor='none')
                ax.add_patch(rect)
                ax.text(x1, y1-5, f"{conf:.2f}", color='red', fontsize=8)

            # Draw GT boxes in green
            for gt in gt_boxes[0]:
                x1, y1, x2, y2 = gt
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                         linewidth=2, edgecolor='g', facecolor='none')
                ax.add_patch(rect)

            plt.axis("off")
            plt.savefig(f"detections_{idx}.png", bbox_inches="tight")
            plt.close(fig)
    # Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(all_labels, all_scores)
    ap = average_precision_score(all_labels, all_scores)

    return precision, recall, ap



    precision, recall, ap = evaluate(rcnn, ph_loader_train, iou_thresh=0.5)

    print("Average Precision (AP):", ap)


    plt.plot(recall, precision, marker='.')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall curve (AP={ap:.3f})")
    plt.savefig("precision_recall_curve")

    
"""