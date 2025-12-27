import xml.etree.ElementTree as ET
from PIL import Image
import torch
import torchvision.transforms as transforms
import glob
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import numpy as np
import random

import collections
from selective_search import selective_search

DATA_PATH = '/dtu/datasets1/02516/potholes'

class PotholeDataset(torch.utils.data.Dataset):
    def __init__(self, transform=None):
        'Initialization'
        self.transform = transform
        
        self.image_paths = sorted(glob.glob(DATA_PATH + '/images/*.png'))
        self.label_paths = sorted(glob.glob(DATA_PATH + '/annotations/*.xml'))
        
        assert len(self.image_paths) == len(self.label_paths), "Mismatch between images and labels"
        print(f"Number of loaded images: {len(self.image_paths)}, Number of loaded labels: {len(self.label_paths)}")

    def __len__(self):
        'Returns the total number of samples'
        return len(self.image_paths)

    def __getitem__(self, idx):
        'Generates one sample of data'
        image_path = self.image_paths[idx]
        label_path = self.label_paths[idx]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Parse XML
        tree = ET.parse(label_path)
        root = tree.getroot()

        boxes = []
        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)
            boxes.append([xmin, ymin, xmax, ymax])

        # Apply transforms if any
        if self.transform:
            image = self.transform(image)

        return image, boxes

##### Data Loader For RCNN #####

DATA_PROPOSALS_PATH = '/zhome/f2/a/224066/Project4/PotHoleLib/pothole_proposals.pt'
class PotHoleProposalsDataset(torch.utils.data.Dataset): 
    def __init__(self, transform=None):
        'Initialization'

        # Load precomputed SS-proposals
        self.proposals = torch.load(DATA_PROPOSALS_PATH)
        
        # Save boxes and labels and their origin (imageid)
        self.boxes = self.proposals["boxes"]
        self.image_ids = self.proposals["image_ids"]
        self.labels = self.proposals["labels"]

        print(f"Number of loaded proposals: {len(self.boxes)}, Number of loaded indices: {len(self.image_ids)}, Number of loaded labels: {len(self.labels)}")
        print(f"First proposal boxes: {self.boxes.shape}, First image_ids: {self.image_ids.shape}, First labels: {self.labels.shape}")

        self.transform = transform
        
        # Load Ground Truth Dataset
        self.phdata = PotholeDataset() # transform=transforms.ToTensor() not because effinet takes PIL

        # Add ground truth
        gt_boxes = []
        gt_ids = []
        gt_labels = []
        for i, (_, boxes) in enumerate(self.phdata):
            gt_boxes.extend(boxes)
            gt_ids.extend([i]*len(boxes))
            gt_labels.extend([1]*len(boxes))   # plain ints

        # Convert GT lists to tensors
        gt_boxes = torch.tensor(gt_boxes, dtype=torch.float32)
        gt_ids = torch.tensor(gt_ids, dtype=torch.int64)
        gt_labels = torch.tensor(gt_labels, dtype=torch.int64)

        # Concatenate
        self.boxes = torch.cat([self.boxes, gt_boxes], dim=0)
        self.image_ids = torch.cat([self.image_ids, gt_ids], dim=0)
        self.labels = torch.cat([self.labels, gt_labels], dim=0)

        # Count correctly
        label_counts = collections.Counter(self.labels.tolist())
        print(f"Class distribution: {label_counts}")

        print("Starting to filter out:")
        # Get indices of positives and negatives
        pos_indices = [i for i, l in enumerate(self.labels) if l == 1]
        neg_indices = [i for i, l in enumerate(self.labels) if l == 0]

        # Sample negatives: 2x positives
        neg_sample = random.sample(neg_indices, 2 * len(pos_indices))

        # Keep only selected indices
        keep_indices = pos_indices + neg_sample

        # Subset tensors
        self.boxes = self.boxes[keep_indices]
        self.image_ids = self.image_ids[keep_indices]
        self.labels = self.labels[keep_indices]

        print(f"Balanced dataset: {len(self.boxes)} samples "
            f"({self.labels.sum().item()} positives, "
            f"{(self.labels==0).sum().item()} negatives)")

        

    def __len__(self):
        'Returns the total number of samples'
        return len(self.boxes)

    def __getitem__(self, idx):
        # Get box coordinates
        # Define transform pipeline for EfficientNet
        

        # In __getitem__ of PotHoleProposalsDataset
        x1, y1, x2, y2 = [int(coord.item()) for coord in self.boxes[idx]]
        img_id = int(self.image_ids[idx].item())

        origin_img, _ = self.phdata[img_id]          # PIL image
        cropped = origin_img.crop((x1, y1, x2, y2))  # crop as PIL
        img = self.transform(cropped)                # now [3,224,224]

        label = int(self.labels[idx].item())
        target = label   # just 0 or 1
        return img, target



### Dataloader for NMS
class OD_Dataset:
    def __init__(self, transform_to_crops=None):
        # Load precomputed SS-proposals
        self.proposals = torch.load(DATA_PROPOSALS_PATH)
        self.ss_boxes = self.proposals["boxes"]
        self.ss_image_ids = self.proposals["image_ids"]

        # Load Ground Truth Dataset
        self.phdata = PotholeDataset()  # EfficientNet wants PIL, so no ToTensor here
        self.transform = transform_to_crops

        # Build GT lookup
        self.gt_boxes = []
        self.gt_image_ids = []
        for i, (_, boxes) in enumerate(self.phdata):
            self.gt_boxes.append(torch.tensor(boxes, dtype=torch.float32))
            self.gt_image_ids.append(i)

    def __getitem__(self, img_id):
        # Get all proposals for this image
        indices = (self.ss_image_ids == img_id).nonzero(as_tuple=True)[0]
        crops = []
        boxes = []

        origin_img, _ = self.phdata[img_id]  # PIL image

        for idx in indices:
            x1, y1, x2, y2 = [int(coord.item()) for coord in self.ss_boxes[idx]]
            cropped = origin_img.crop((x1, y1, x2, y2))
            if self.transform:
                cropped = self.transform(cropped)
            crops.append(cropped)
            boxes.append([x1, y1, x2, y2])

        # Ground truth boxes for this image
        gt_boxes = self.gt_boxes[img_id]

        return crops, torch.tensor(boxes, dtype=torch.float32), gt_boxes, origin_img

    def __len__(self):
        return len(self.phdata)







def draw_bboxes(img,boxes,out_path="example_with_boxes.png",color="red"):
    
    # Convert tensor back to PIL for drawing (if transform was ToTensor)
    if isinstance(img, torch.Tensor):
        img = transforms.ToPILImage()(img)

    # Draw bounding boxes
    draw = ImageDraw.Draw(img)
    for box in boxes:
        xmin, ymin, xmax, ymax = box
        draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=2)

    # Save to disk
    img.save(out_path)
    print(f"Saved example image with bounding boxes to {out_path}")

    # Optionally show inline
    #plt.imshow(img)
    #plt.axis("off")
    #plt.show()



def compute_iou(boxA, boxB):
    # box format: [x_min, y_min, x_max, y_max]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea
    return interArea / unionArea if unionArea > 0 else 0.0


def recall_and_mabo(gt_boxes, ss_boxes, iou_thresh=0.5):
    recalls = []
    best_overlaps = []

    for gt in gt_boxes:
        ious = [compute_iou(gt, ss) for ss in ss_boxes]
        max_iou = max(ious) if ious else 0.0
        best_overlaps.append(max_iou)
        recalls.append(max_iou >= iou_thresh)

    recall = np.mean(recalls)  # fraction of GT covered
    mabo = np.mean(best_overlaps)
    return recall, mabo

