import os
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def main():
    # 1. Load model terbaik hasil training
    model_path = r"D:\YOLO\sortir_pinang_yolo11\eksperimen_12\weights\best.pt"
    model = YOLO(model_path)

    # 2. Path ke folder test
    test_dir = r"D:\YOLO\Sortir-Pinang-3\test"

    y_true = []
    y_pred = []

    class_names = sorted(os.listdir(test_dir)) 

    print("=======================================================")
    print("Mengevaluasi Model pada Dataset Test... Mohon Tunggu...")
    print("=======================================================")

    # Proses kalkulasi prediksi gambar
    for class_idx, class_name in enumerate(class_names):
        class_folder = os.path.join(test_dir, class_name)
        if not os.path.isdir(class_folder):
            continue
            
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            results = model(img_path, verbose=False)
            pred_idx = results[0].probs.top1
            
            y_true.append(class_idx)
            y_pred.append(pred_idx)

    # 3. Hitung Metrik Evaluasi
    persen_akurasi = accuracy_score(y_true, y_pred) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')

    # 4. Tampilkan Hasil Akhir dalam Bentuk Persentase (%)
    print("\n=======================================================")
    print("               HASIL EVALUASI MODEL YOLO11             ")
    print("=======================================================")
    print(f" AKURASI KESELURUHAN (Accuracy) : {persen_akurasi:.2f}%")
    print(f" RATA-RATA PRESISI (Precision)  : {precision * 100:.2f}%")
    print(f" RATA-RATA RECALL               : {recall * 100:.2f}%")
    print(f" RATA-RATA F1-SCORE             : {f1 * 100:.2f}%")
    print("=======================================================")

    # 5. Tampilkan Detail Persentase Per Kelas
    print("\n> DETAIL PERSENTASE PER KELAS:")
    p_class, r_class, f1_class, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    for i, name in enumerate(class_names):
        print(f"\n Kelas [{name}]:")
        print(f"   - Precision : {p_class[i]*100:.2f}%")
        print(f"   - Recall    : {r_class[i]*100:.2f}%")
        print(f"   - F1-Score  : {f1_class[i]*100:.2f}%")
    print("-------------------------------------------------------")

    # =================================================================
    # 6. VISUALISASI GRAFIK
    # =================================================================
    print("\n[INFO] Menghasilkan grafik visualisasi...")

    # --- GRAFIK 1: Bar Chart Metrik Keseluruhan ---
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [persen_akurasi, precision * 100, recall * 100, f1 * 100]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(metrics_names, metrics_values, color=['#4C72B0', '#55A868', '#C44E52', '#8172B3'])
    
    # Tambahkan teks angka di atas bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.2f}%', ha='center', va='bottom', fontsize=10)

    plt.ylim(0, 110)
    plt.title('Metrik Evaluasi Keseluruhan Model YOLO11', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Persentase (%)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Simpan grafik metrik
    plt.savefig('hasil_metrik_keseluruhan.png', dpi=300, bbox_inches='tight')
    plt.close()

    # --- GRAFIK 2: Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, cbar=False,
                annot_kws={"size": 12, "weight": "bold"})
    
    plt.title('Confusion Matrix Sortir Pinang', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Kelas Prediksi (Predicted)', fontsize=12, labelpad=10)
    plt.ylabel('Kelas Asli (Actual)', fontsize=12, labelpad=10)
    
    # Simpan grafik confusion matrix
    plt.savefig('confusion_matrix_pinang.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("=======================================================")
    print("[SUKSES] Grafik berhasil disimpan:")
    print(" 1. hasil_metrik_keseluruhan.png")
    print(" 2. confusion_matrix_pinang.png")
    print("=======================================================")

if __name__ == "__main__":
    main()