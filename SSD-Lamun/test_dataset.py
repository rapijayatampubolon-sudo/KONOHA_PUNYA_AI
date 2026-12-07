from pathlib import Path
from dataset import LamunDataset

ROOT = Path(r"C:\code gabut\dataset_lamun_ssd")

train_dataset = LamunDataset(
    root_dir=ROOT,
    annotation_file=ROOT / "annotations" / "instances_train.json",
)

print("Jumlah gambar:", len(train_dataset))

image, target = train_dataset[0]

print("Ukuran gambar:", image.shape)
print("Tipe data gambar:", image.dtype)
print("Jumlah bounding box:", len(target["boxes"]))
print("Bounding box pertama:", target["boxes"][0])
print("Label pertama:", target["labels"][0])
