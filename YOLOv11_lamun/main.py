from ultralytics import YOLO
import cv2
import os
from tkinter import Tk, filedialog

# 1. Load model YOLOv11 yang sudah dilatih
model = YOLO("models/best.pt")

# 2. Membuka jendela untuk memilih gambar
root = Tk()
root.withdraw()

print("Silakan pilih gambar lamun yang ingin dideteksi...")

image_path = filedialog.askopenfilename(
    title="Pilih Gambar Lamun",
    filetypes=[
        ("File Gambar", "*.jpg *.jpeg *.png *.bmp"),
        ("Semua File", "*.*")
    ]
)

# 3. Periksa apakah gambar dipilih
if not image_path:
    print("Tidak ada gambar yang dipilih. Program dihentikan.")
    exit()

print(f"\nGambar yang dipilih: {image_path}")

# 4. Melakukan deteksi menggunakan YOLOv11
results = model.predict(
    source=image_path,
    conf=0.25,
    imgsz=640,
    save=False
)

# 5. Menampilkan hasil deteksi
for result in results:
    print("\n===== HASIL DETEKSI LAMUN =====")

    if len(result.boxes) == 0:
        print("Tidak ditemukan objek lamun.")
    else:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            print(
                f"Jenis Lamun: {class_name} | "
                f"Confidence: {confidence:.2%}"
            )

    # 6. Menyimpan gambar hasil deteksi
    annotated_image = result.plot()

    os.makedirs("hasil_deteksi", exist_ok=True)

    output_path = os.path.join(
        "hasil_deteksi",
        "hasil_lamun.jpg"
    )

    cv2.imwrite(output_path, annotated_image)

    print(f"\nHasil deteksi disimpan di: {output_path}")

    # 7. Menampilkan gambar hasil deteksi
    cv2.imshow("YOLOv11 - Deteksi Lamun", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

root.destroy()