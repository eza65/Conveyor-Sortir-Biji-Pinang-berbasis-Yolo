#include <Arduino.h>
#include <Servo.h>

// --- KONFIGURASI PIN AMAN ---
#define IR_PIN 14          // PIN D5 
#define RELAY_PIN 5      // PIN D1 (GPIO14) - Relay Konveyor
#define SERVO_PIN 0      // PIN D3 

Servo servoSortir;

bool menungguKamera = false;

void setup() {
  // Gunakan baud rate standar yang bersih
  Serial.begin(115200);

  pinMode(IR_PIN, INPUT_PULLUP);      
  pinMode(RELAY_PIN, OUTPUT);  
  pinMode(LED_BUILTIN, OUTPUT);
  
  digitalWrite(LED_BUILTIN, HIGH); 

  servoSortir.attach(SERVO_PIN, 544, 2500);  
  
  // KONDISI AWAL
  digitalWrite(RELAY_PIN, LOW);   // Konveyor JALAN
  servoSortir.write(90);          // Servo standby 90
}

void loop() {
  int irStatus = digitalRead(IR_PIN);

  // 1. LOGIKA SENSOR IR (DETEKSI PINANG BARU)
  if (irStatus == LOW && !menungguKamera) {
    digitalWrite(RELAY_PIN, HIGH); // 1. KONVEYOR MATI SEKETIKA
    servoSortir.write(90);         // 2. Pastikan servo di tengah
    
    menungguKamera = true;         // 3. Kunci sistem
    
    // --- PERBAIKAN UTAMA ---
    // 4. Beri jeda agar inersia konveyor habis, pinang berhenti sempurna, 
    // dan kamera punya waktu menyesuaikan fokus/cahaya.
    delay(1500); // Jeda 1.5 detik (1500 ms). Ubah ke 2000 jika dirasa masih kurang lama.
    
    // 5. Setelah fisik 100% diam mematung, BARU kirim sinyal ke Python
    Serial.println("I"); 
  }

  // 2. LOGIKA MEMBACA HASIL DARI KAMERA YOLO
  if (menungguKamera && Serial.available() > 0) {
    char perintah = Serial.read();

    if (perintah == 'A') {
      digitalWrite(RELAY_PIN, LOW);  // KONVEYOR LANGSUNG JALAN
      servoSortir.write(180);        // SERVO BERGERAK KE 180
      
      digitalWrite(LED_BUILTIN, LOW);  delay(200);  digitalWrite(LED_BUILTIN, HIGH); 

      delay(1000);
      menungguKamera = false;        // Buka kunci
    } 
    
    else if (perintah == 'B') {
      servoSortir.write(0);          // Servo ke 0 derajat
      delay(500);                    // Jeda drop pinang
      
      servoSortir.write(90);          
      delay(400);                    // Jeda kembali ke 90
      
      digitalWrite(RELAY_PIN, LOW);  // KONVEYOR JALAN LAGI
      
      digitalWrite(LED_BUILTIN, LOW); delay(100);  digitalWrite(LED_BUILTIN, HIGH); delay(100);
      digitalWrite(LED_BUILTIN, LOW); delay(100);  digitalWrite(LED_BUILTIN, HIGH);
      
      menungguKamera = false;        // Buka kunci
    }
  }
}