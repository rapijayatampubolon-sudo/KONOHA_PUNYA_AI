from ultralytics import YOLO
from pathlib import Path
import csv

MODEL_PATH = "models/best.pt"
DATASET_PATH = "dataset_lamun_final/data.yaml"

IMAGE_SIZE = 640
DEVICE = "cpu"  

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH}"
    )
if not Path(DATASET_PATH).exists():
    raise FileNotFoundError(
        f"Data YAML tidak ditemukan: {DATASET_PATH}"
    )

print("Memuat model YOLOv11...")
model = YOLO(MODEL_PATH)

print("Model berhasil dimuat!")
print("\nDaftar kelas:")
for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")

print("\nMemulai evaluasi YOLOv11...")
print("Mohon tunggu sampai proses selesai.\n")
metrics = model.val(
    data=DATASET_PATH,
    split="test",
    imgsz=IMAGE_SIZE,
    batch=8,
    conf=0.001,
    iou=0.7,
    device=DEVICE,
    workers=0,
    plots=True,
    verbose=True,
    project="hasil_evaluasi",
    name="YOLOv11_test",
    exist_ok=True
)

precision = metrics.box.mp
recall = metrics.box.mr
map50 = metrics.box.map50
map5095 = metrics.box.map

print("\n======================================")
print("       HASIL EVALUASI YOLOv11")
print("======================================")
print(f"Precision : {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall    : {recall:.4f} ({recall*100:.2f}%)")
print(f"mAP50     : {map50:.4f} ({map50*100:.2f}%)")
print(f"mAP50-95  : {map5095:.4f} ({map5095*100:.2f}%)")

print("======================================")
print("\nHASIL MAP50-95 PER KELAS:")
class_results = []

for class_id, class_name in model.names.items():
    class_map = metrics.box.maps[class_id]
    print(
        f"{class_name}: "
        f"{class_map:.4f} ({class_map*100:.2f}%)"
    )
    class_results.append([
        class_name,
        round(float(class_map), 4),
        round(float(class_map * 100), 2)
    ])

output_dir = Path("hasil_evaluasi")
output_dir.mkdir(exist_ok=True)
csv_path = output_dir / "hasil_evaluasi_yolo11.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Metrik", "Nilai", "Persentase"])
    writer.writerow(["Precision", round(float(precision), 4),
                     round(float(precision * 100), 2)])
    writer.writerow(["Recall", round(float(recall), 4),
                     round(float(recall * 100), 2)])
    writer.writerow(["mAP50", round(float(map50), 4),
                     round(float(map50 * 100), 2)])
    writer.writerow(["mAP50-95", round(float(map5095), 4),
                     round(float(map5095 * 100), 2)])
    writer.writerow([])
    writer.writerow(["Nama Kelas", "mAP50-95", "Persentase"])

    writer.writerows(class_results)

print("\nEvaluasi selesai!")
print(f"Hasil CSV tersimpan di: {csv_path}")
print(f"Grafik evaluasi tersimpan di: {metrics.save_dir}")