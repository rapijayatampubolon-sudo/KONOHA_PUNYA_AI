import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection import (
    ssd300_vgg16,
    SSD300_VGG16_Weights,
)

from dataset import LamunDataset


# Lokasi dataset dan folder project
ROOT = Path(r"C:\code gabut\dataset_lamun_ssd")
OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

# Pengaturan training
BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 0.0001

NUM_CLASSES = 5  # 4 kelas lamun + 1 background

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


def collate_fn(batch):
    return tuple(zip(*batch))


def prepare_model():
    print("Memuat model SSD300-VGG16 pretrained...")

    model = ssd300_vgg16(
        weights=SSD300_VGG16_Weights.DEFAULT
    )

    # Ganti classifier agar menghasilkan 5 kelas:
    # background + 4 jenis lamun.
    classification_head = model.head.classification_head

    for index, old_layer in enumerate(classification_head.module_list):
        in_channels = old_layer.in_channels
        num_anchors = old_layer.out_channels // classification_head.num_columns

        classification_head.module_list[index] = nn.Conv2d(
            in_channels,
            num_anchors * NUM_CLASSES,
            kernel_size=3,
            padding=1,
        )

    classification_head.num_columns = NUM_CLASSES
    model.num_classes = NUM_CLASSES

    return model


def main():
    train_json = ROOT / "annotations" / "instances_train.json"
    valid_json = ROOT / "annotations" / "instances_valid.json"

    train_dataset = LamunDataset(ROOT, train_json)
    valid_dataset = LamunDataset(ROOT, valid_json)

    train_dataset = LamunDataset(ROOT, train_json)
    valid_dataset = LamunDataset(ROOT, valid_json)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = prepare_model().to(device)

    checkpoint_path = OUTPUT_DIR / "ssd_lamun_best.pth"

    print("Melanjutkan training dari checkpoint sebelumnya...")
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=0.0005,
    )

    best_valid_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0
        # Bekukan statistik BatchNorm selama validasi.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

        total_valid_loss = 0.0
        for step, (images, targets) in enumerate(train_loader, start=1):
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

            if step % 10 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"Step {step}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        average_train_loss = total_train_loss / len(train_loader)

        # Validasi menggunakan mode training untuk mendapatkan loss,
        # tetapi tanpa menghitung gradien atau mengubah bobot.
        model.train()
        total_valid_loss = 0.0

        with torch.no_grad():
            for images, targets in valid_loader:
                images = [image.to(device) for image in images]
                targets = [
                    {key: value.to(device) for key, value in target.items()}
                    for target in targets
                ]

                loss_dict = model(images, targets)
                total_valid_loss += sum(loss_dict.values()).item()

        average_valid_loss = total_valid_loss / len(valid_loader)

        print(f"\nEpoch {epoch + 1} selesai")
        print(f"Train loss: {average_train_loss:.4f}")
        print(f"Valid loss: {average_valid_loss:.4f}")

        if average_valid_loss < best_valid_loss:
            best_valid_loss = average_valid_loss
            torch.save(
                model.state_dict(),
                OUTPUT_DIR / "ssd_lamun_extended_best.pth",
            )
            print("Model terbaik disimpan.")

        print("-" * 40)

    print("Training selesai.")


if __name__ == "__main__":
    main()
