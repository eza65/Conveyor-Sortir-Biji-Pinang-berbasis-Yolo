import os
import torch
from roboflow import Roboflow
from ultralytics import YOLO

def main():
    print("==================================================")
    print("      PROSES TRAINING YOLO11 - SORTIR PINANG      ")
    print("==================================================")

    # 1. Verifikasi Ketersediaan CUDA (GPU)
    print("\n[INFO] Memeriksa ketersediaan CUDA...")
    if torch.cuda.is_available():
        device = 0  # Menggunakan GPU pertama (cuda:0)
        print(f"[SUKSES] CUDA Terdeteksi!")
        print(f"         GPU yang digunakan: {torch.cuda.get_device_name(0)}")
        print(f"         Versi CUDA PyTorch: {torch.version.cuda}")
    else:
        device = 'cpu'
        print("[PERINGATAN] CUDA TIDAK terdeteksi. Training akan berjalan menggunakan CPU.")
        print("             Proses training menggunakan CPU akan berjalan SANGAT LAMBAT.")

    # 2. Unduh Dataset dari Roboflow
    print("\n[INFO] Mengunduh dataset dari Roboflow...")
    try:
        # PENTING: Segera ganti API Key ini di dashboard Roboflow demi keamanan akun Anda
        rf = Roboflow(api_key="Fg49QymYQoO4D8Cx1Il7")
        project = rf.workspace("reza-kurniawan-njio8").project("sortir-pinang")
        version = project.version(3)
        
        # Format "yolov8" digunakan karena struktur data.yaml sama dengan YOLO11
        dataset = version.download("folder")
        #path_data_yaml = os.path.join(dataset.location, "data.yaml")
        print(f"[SUKSES] Dataset berhasil diunduh ke: {dataset.location}")
    except Exception as e:
        print(f"[ERROR] Gagal mengunduh dataset: {e}")
        return

    # 3. Inisialisasi Model YOLO11
    print("\n[INFO] Menginisialisasi arsitektur model YOLO11...")
    # Menggunakan yolo11n.pt (versi Nano) sebagai dasar (pre-trained weights)
    # Anda bisa menggantinya dengan 'yolo11s.pt' (Small) atau 'yolo11m.pt' (Medium) jika ingin akurasi lebih tinggi
    model = YOLO("yolo11n-cls.pt")

    # 4. Mulai Proses Training dengan CUDA
    print("\n[INFO] Memulai proses training model...")
    print("--------------------------------------------------")
    
    results = model.train(
        data=dataset.location,   # Langsung arahkan ke folder dataset, bukan data.yaml
        epochs=100,
        imgsz=640,
        batch=8,
        device=device,
        workers=4,
        plots=True,
        save=True,
        project="sortir_pinang_yolo11",
        name="eksperimen_1"
)

    print("--------------------------------------------------")
    print("[SUKSES] Proses training telah selesai!")
    print(f"[INFO] Semua hasil grafik, log, dan bobot model terbaik (best.pt) tersimpan di folder:")
    print(f"       'sortir_pinang_yolo11/eksperimen_1/weights/best.pt'")

if __name__ == "__main__":
    main()