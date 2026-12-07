import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import PILToTensor, ConvertImageDtype

from train import prepare_model


ROOT = Path(r"C:\code gabut\dataset_lamun_ssd")
MODEL_PATH = Path("models/ssd_lamun_extended_best.pth")
TEST_JSON = ROOT / "annotations" / "instances_test.json"
OUTPUT_DIR = Path("prediction_results")

OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
SCORE_THRESHOLD = 0.25
NUMBER_OF_IMAGES = 6
RANDOM_SEED = 42

CLASS_NAMES = {
    1: "Cymodocea rotundata",
    2: "Enhalus acoroides",
    3: "Syringodium isoetifolium",
    4: "Thalassia hemprichii",
}


def main():
    with open(TEST_JSON, "r", encoding="utf-8") as file:
        coco = json.load(file)

    images = coco["images"]
    annotations = coco["annotations"]

    random.seed(RANDOM_SEED)
    selected_images = random.sample(
        images,
        min(NUMBER_OF_IMAGES, len(images)),
    )

    annotations_by_image = {}
    for annotation in annotations:
        annotations_by_image.setdefault(
            annotation["image_id"], []
        ).append(annotation)

    model = prepare_model()
    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    transform = ConvertImageDtype(torch.float32)

    print("Membuat visualisasi prediksi SSD...")

    with torch.inference_mode():
        for index, image_info in enumerate(
            selected_images, start=1
        ):
            image_path = ROOT / image_info["file_name"]
            original_image = Image.open(image_path).convert("RGB")

            image_tensor = transform(PILToTensor()(original_image))
            output = model([image_tensor.to(DEVICE)])[0]

            canvas = original_image.copy()
            draw = ImageDraw.Draw(canvas)

            # Gambar anotasi sebenarnya dengan warna hijau.
            for annotation in annotations_by_image.get(
                image_info["id"], []
            ):
                x, y, width, height = annotation["bbox"]
                category_id = annotation["category_id"]

                draw.rectangle(
                    [x, y, x + width, y + height],
                    outline="lime",
                    width=3,
                )

                name = CLASS_NAMES.get(
                    category_id, str(category_id)
                )
                draw.text(
                    (x, max(0, y - 14)),
                    f"GT: {name}",
                    fill="lime",
                    stroke_width=2,
                    stroke_fill="black",
                )

            # Gambar hasil prediksi dengan warna merah.
            for box, label, score in zip(
                output["boxes"].cpu(),
                output["labels"].cpu(),
                output["scores"].cpu(),
            ):
                if score.item() < SCORE_THRESHOLD:
                    continue

                x1, y1, x2, y2 = box.tolist()
                category_id = int(label.item())
                name = CLASS_NAMES.get(
                    category_id, str(category_id)
                )

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="red",
                    width=3,
                )

                draw.text(
                    (x1, min(original_image.height - 15, y2)),
                    f"SSD: {name} {score.item():.2f}",
                    fill="red",
                    stroke_width=2,
                    stroke_fill="white",
                )

            output_path = OUTPUT_DIR / f"prediksi_{index:02d}.jpg"
            canvas.save(output_path)

            print(f"Tersimpan: {output_path.resolve()}")

    print("Selesai membuat visualisasi.")


if __name__ == "__main__":
    main()
