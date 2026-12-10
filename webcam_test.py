import cv2
from ultralytics import YOLO

def main():
    # 1. Load model terbaik hasil training
    model_path = r"D:\YOLO\sortir_pinang_yolo11\eksperimen_12\weights\best.pt"
    model = YOLO(model_path)

    # 2. Inisialisasi Webcam
    # Angka 0 biasanya untuk webcam internal laptop. 
    # Jika menggunakan USB Webcam eksternal, ganti angka 0 menjadi 1 atau 2.
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("[ERROR] Kamera tidak dapat diakses atau tidak ditemukan.")
        return

    print("\n[INFO] Berhasil terhubung ke Webcam.")
    print("[INFO] Tekan tombol 'q' pada keyboard untuk keluar dari program.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal mengambil gambar dari webcam.")
            break

        # 3. Prediksi frame video dari webcam
        results = model(frame, verbose=False)
        result = results[0]

        # 4. Ambil data hasil prediksi teratas
        top1_idx = result.probs.top1
        class_name = result.names[top1_idx]             # Nama Kelas (misal: Pinang_Bagus)
        confidence = result.probs.top1conf.item() * 100  # Nilai akurasi dalam persen

        # 5. Visualisasi Teks pada Layar Video
        text = f"Hasil: {class_name} ({confidence:.2f}%)"
        
        # Warna teks (Format BGR): Hijau jika akurasi > 70%, Merah jika di bawahnya
        color = (0, 255, 0) if confidence > 70 else (0, 0, 255)
        
        # Tulis hasil klasifikasi ke frame video
        cv2.putText(frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

        # 6. Tampilkan ke Jendela Layar Baru
        cv2.imshow("YOLO11 Klasifikasi - Sortir Pinang Real-Time", frame)

        # Batasan keluar program menggunakan tombol 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Bersihkan resource memori dan tutup jendela kamera
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program webcam selesai dikerjakan.")

if __name__ == "__main__":
    main()