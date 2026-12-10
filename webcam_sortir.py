import cv2
import serial
import time
from ultralytics import YOLO

def main():
    COM_PORT = 'COM12' 
    BAUD_RATE = 115200

    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=0.05, write_timeout=1)
        time.sleep(2) 
        print(f"[SUKSES] Terhubung ke ESP8266 di {COM_PORT}")
    except Exception as e:
        print(f"[ERROR] Gagal terhubung ke {COM_PORT}: {e}")
        ser = None

    model_path = r"D:\YOLO\sortir_pinang_yolo11\eksperimen_12\weights\best.pt"
    model = YOLO(model_path)
    cap = cv2.VideoCapture(1)
    
    status_servo = "STANDBY (MENUNGGU IR)"
    color_ui = (255, 255, 255)
    class_name = "-"
    confidence = 0.0

    print("\n[INFO] Sistem Sortir Terintegrasi Dimulai. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. CEK SINYAL DARI ESP8266
        if ser and ser.in_waiting > 0:
            sinyal_ir_valid = False
            
            try:
                # Bersihkan antrean serial
                while ser.in_waiting > 0:
                    raw_data = ser.readline()
                    data_masuk = raw_data.decode('utf-8', errors='ignore').strip()
                    if data_masuk == "I":
                        sinyal_ir_valid = True
            except Exception as e:
                pass 

            # 2. EKSEKUSI KLASIFIKASI
            if sinyal_ir_valid:
                print("\n[MESSAGES] Sinyal IR masuk. Menunggu pinang pas di tengah kamera...")
                
                # Tampilkan status di UI sementara (opsional)
                cv2.putText(frame, "MENUNGGU POSISI PAS...", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                cv2.imshow("Sistem Sortir Pinang Real-Time", frame)
                cv2.waitKey(1)
                
                # --- PERBAIKAN KRUSIAL: TIMER JEDA + FLUSHING BUFFER ---
                # Beri waktu 1.2 detik agar konveyor benar-benar diam dan pinang masuk ke tengah frame
                waktu_mulai = time.time()
                while time.time() - waktu_mulai < 1.2: 
                    cap.read() # Terus buang frame lama selama konveyor melambat
                # --------------------------------------------------------
                
                # Sekarang konveyor pasti sudah diam. Ambil gambar penentu yang tajam!
                ret, frame_analisis = cap.read()
                
                if ret:
                    print("[INFO] Frame fokus didapatkan! Memulai klasifikasi YOLO...")
                    results = model(frame_analisis, verbose=False)
                    result = results[0]

                    top1_idx = result.probs.top1
                    class_name = result.names[top1_idx]
                    confidence = result.probs.top1conf.item() * 100
                    nama_kelas_low = class_name.lower().strip()

                    # 3. PENGIRIMAN PERINTAH AKTUATOR KE ESP8266
                    if confidence > 70:
                        if "grade a" in nama_kelas_low:
                            status_servo = "SORTIR GRADE A (SERVO 180)"
                            color_ui = (0, 255, 0)
                            ser.write(b'A')
                            ser.flush() 
                            print(f"[HASIL] GRADE A ({confidence:.1f}%) -> Perintah 'A' Dikirim")
                            
                        elif "grade b" in nama_kelas_low:
                            status_servo = "SORTIR GRADE B (SERVO 0)"
                            color_ui = (0, 0, 255)
                            ser.write(b'B')
                            ser.flush()
                            print(f"[HASIL] GRADE B ({confidence:.1f}%) -> Perintah 'B' Dikirim")
                    else:
                        status_servo = "DEFAULT GRADE B (AMBIGU)"
                        color_ui = (255, 165, 0)
                        ser.write(b'B')
                        ser.flush()
                        print(f"[WARN] Akurasi Rendah ({confidence:.1f}%) -> Perintah 'B' Dikirim")
                
                # Tahan layar sejenak
                cv2.putText(frame_analisis, "MEMPROSES...", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Sistem Sortir Pinang Real-Time", frame_analisis)
                cv2.waitKey(500) 
                
                # Reset untuk pinang selanjutnya
                status_servo = "STANDBY (MENUNGGU IR)"
                color_ui = (255, 255, 255)
                class_name = "-"
                confidence = 0.0
                print("[INFO] Siap menerima pinang berikutnya...")

        # Tampilkan data UI Standby
        text_deteksi = f"Objek Terakhir: {class_name} ({confidence:.1f}%)"
        text_servo = f"Status: {status_servo}"
        cv2.putText(frame, text_deteksi, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_ui, 2)
        cv2.putText(frame, text_servo, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Sistem Sortir Pinang Real-Time", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if ser: ser.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()