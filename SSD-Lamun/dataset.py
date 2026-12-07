import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import PILToTensor, ConvertImageDtype


class LamunDataset(Dataset):
    def __init__(self, root_dir, annotation_file):
        self.root_dir = Path(root_dir)

        with open(annotation_file, "r", encoding="utf-8") as file:
            coco = json.load(file)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        self.categories = {
            category["id"]: category["name"]
            for category in coco["categories"]
        }

        self.annotations_by_image = {}

        for annotation in self.annotations:
            image_id = annotation["image_id"]

            if image_id not in self.annotations_by_image:
                self.annotations_by_image[image_id] = []

            self.annotations_by_image[image_id].append(annotation)

        self.image_transform = ConvertImageDtype(torch.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_info = self.images[index]

        image_path = self.root_dir / image_info["file_name"]

        image = Image.open(image_path).convert("RGB")
        image = PILToTensor()(image)
        image = self.image_transform(image)

        image_id = image_info["id"]
        annotations = self.annotations_by_image.get(image_id, [])

        boxes = []
        labels = []

        for annotation in annotations:
            x, y, width, height = annotation["bbox"]

            # Ubah format COCO [x, y, lebar, tinggi]
            # menjadi format SSD [x1, y1, x2, y2].
            x1 = x
            y1 = y
            x2 = x + width
            y2 = y + height

            if width <= 0 or height <= 0:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(annotation["category_id"])

        if boxes:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id]),
        }

        return image, target
