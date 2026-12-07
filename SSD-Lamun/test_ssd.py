from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    ssd300_vgg16,
    SSD300_VGG16_Weights,
)

# Ganti dengan lokasi gambar yang benar-benar ada di laptopmu
IMAGE_PATH = r"C:\code gabut\dataset_lamun_ssd\test\images\dehazed_enhanced_Cymodocea_16_jpg.rf.e1ff7777da8fdbea838943050481d15b_25a298cb.jpg"


OUTPUT_PATH = "hasil_test_ssd.jpg"
CONFIDENCE_THRESHOLD = 0.30


def main():
    image_path = Path(IMAGE_PATH)

    if not image_path.is_file():
        print("Gambar tidak ditemukan:", image_path)
        print("Silakan periksa IMAGE_PATH.")
        return

    device = torch.device("cpu")
    print("Device:", device)
    print("Memuat model SSD300-VGG16...")

    weights = SSD300_VGG16_Weights.DEFAULT
    model = ssd300_vgg16(weights=weights).to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = weights.transforms()(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    categories = weights.meta["categories"]
    draw = ImageDraw.Draw(image)
    detected = 0

    for box, label, score in zip(
        prediction["boxes"],
        prediction["labels"],
        prediction["scores"],
    ):
        confidence = score.item()

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = box.tolist()
        class_name = categories[label.item()]

        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        draw.text(
            (x1, max(0, y1 - 18)),
            f"{class_name}: {confidence:.2f}",
            fill="red",
        )

        print(f"{class_name}: {confidence:.2f}")
        detected += 1

    image.save(OUTPUT_PATH)

    print("Jumlah deteksi:", detected)
    print("Hasil disimpan di:", Path(OUTPUT_PATH).resolve())


if __name__ == "__main__":
    main()
