import csv
import json
import time
from pathlib import Path

import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from dataset import LamunDataset
from train import prepare_model


ROOT = Path(r"C:\code gabut\dataset_lamun_ssd")
MODEL_PATH = Path("models/ssd_lamun_extended_best.pth")
OUTPUT_DIR = Path("evaluation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
SCORE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    1: "Cymodocea rotundata",
    2: "Enhalus acoroides",
    3: "Syringodium isoetifolium",
    4: "Thalassia hemprichii",
}


def calculate_precision_recall(predictions, targets):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for prediction, target in zip(predictions, targets):
        pred_boxes = prediction["boxes"].cpu()
        pred_labels = prediction["labels"].cpu()
        pred_scores = prediction["scores"].cpu()

        true_boxes = target["boxes"].cpu()
        true_labels = target["labels"].cpu()

        for class_id in CLASS_NAMES:
            pred_indices = torch.where(
                (pred_labels == class_id)
                & (pred_scores >= SCORE_THRESHOLD)
            )[0]

            gt_indices = torch.where(true_labels == class_id)[0]

            # Proses prediksi dari confidence tertinggi.
            if len(pred_indices) > 0:
                order = torch.argsort(
                    pred_scores[pred_indices],
                    descending=True,
                )
                pred_indices = pred_indices[order]

            matched_gt = set()

            if len(pred_indices) > 0 and len(gt_indices) > 0:
                overlaps = box_iou(
                    pred_boxes[pred_indices],
                    true_boxes[gt_indices],
                )
            else:
                overlaps = torch.zeros(
                    (len(pred_indices), len(gt_indices))
                )

            for pred_position, pred_index in enumerate(pred_indices):
                best_iou, best_gt_position = overlaps[
                    pred_position
                ].max(dim=0) if len(gt_indices) > 0 else (
                    torch.tensor(0.0),
                    torch.tensor(0),
                )

                gt_position = int(best_gt_position)

                if (
                    best_iou.item() >= IOU_THRESHOLD
                    and gt_position not in matched_gt
                ):
                    total_tp += 1
                    matched_gt.add(gt_position)
                else:
                    total_fp += 1

            total_fn += len(gt_indices) - len(matched_gt)

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    return {
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "precision": precision,
        "recall": recall,
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH.resolve()}"
        )

    test_json = ROOT / "annotations" / "instances_test.json"

    test_dataset = LamunDataset(ROOT, test_json)

    print("Jumlah gambar test:", len(test_dataset))
    print("Memuat model SSD...")

    model = prepare_model()
    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        iou_thresholds=[0.50],
        class_metrics=True,
    )

    all_predictions = []
    all_targets = []
    inference_times = []

    print("Memulai evaluasi pada data test...")

    with torch.inference_mode():
        for index in range(len(test_dataset)):
            image, target = test_dataset[index]

            start_time = time.perf_counter()
            output = model([image.to(DEVICE)])[0]
            elapsed = time.perf_counter() - start_time

            inference_times.append(elapsed)

            prediction = {
                "boxes": output["boxes"].cpu(),
                "scores": output["scores"].cpu(),
                "labels": output["labels"].cpu(),
            }

            metric.update(
                [prediction],
                [{
                    "boxes": target["boxes"].cpu(),
                    "labels": target["labels"].cpu(),
                }],
            )

            all_predictions.append(prediction)
            all_targets.append(target)

            if (index + 1) % 20 == 0 or index + 1 == len(test_dataset):
                print(
                    f"Evaluasi: {index + 1}/{len(test_dataset)} gambar"
                )

    map_results = metric.compute()

    pr_results = calculate_precision_recall(
        all_predictions,
        all_targets,
    )

    map_50 = float(map_results["map_50"].item())
    mean_time = sum(inference_times) / len(inference_times)

    per_class_map = {}
    classes = map_results["classes"].tolist()
    class_values = map_results["map_per_class"].tolist()

    for class_id, class_map in zip(classes, class_values):
        class_id = int(class_id)
        if class_id in CLASS_NAMES:
            per_class_map[CLASS_NAMES[class_id]] = float(class_map)

    results = {
        "model": "SSD300-VGG16",
        "test_images": len(test_dataset),
        "map_at_50": map_50,
        "precision_at_score_050_iou_050": pr_results["precision"],
        "recall_at_score_050_iou_050": pr_results["recall"],
        "true_positive": pr_results["true_positive"],
        "false_positive": pr_results["false_positive"],
        "false_negative": pr_results["false_negative"],
        "average_inference_seconds_per_image": mean_time,
        "average_inference_ms_per_image": mean_time * 1000,
        "class_map_at_50": per_class_map,
    }

    report_path = OUTPUT_DIR / "ssd_evaluation.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "ssd_class_map.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Nama kelas", "mAP@0.5"])

        for class_name, class_map in per_class_map.items():
            writer.writerow([class_name, class_map])

    print("\n===== HASIL EVALUASI SSD =====")
    print(f"Jumlah gambar test : {len(test_dataset)}")
    print(f"mAP@0.5            : {map_50:.4f} ({map_50 * 100:.2f}%)")
    print(
        f"Precision          : "
        f"{pr_results['precision']:.4f} "
        f"({pr_results['precision'] * 100:.2f}%)"
    )
    print(
        f"Recall             : "
        f"{pr_results['recall']:.4f} "
        f"({pr_results['recall'] * 100:.2f}%)"
    )
    print(f"Rata-rata inferensi: {mean_time * 1000:.2f} ms/gambar")

    print("\n===== mAP PER KELAS =====")
    for class_name, class_map in per_class_map.items():
        print(f"{class_name}: {class_map:.4f}")

    print("\nLaporan JSON:", report_path.resolve())
    print("Laporan CSV :", csv_path.resolve())


if __name__ == "__main__":
    main()
