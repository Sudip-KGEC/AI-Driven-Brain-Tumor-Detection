#define LED_PIN 8
#define DEBUG_MODE true

char ledState = '0';

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  Serial.begin(9600);
  
  // Wait for serial connection
  while (!Serial) {
    ; // Wait for serial port to connect
  }
  
  Serial.println("Arduino Brain Tumor Detector Ready!");
  Serial.println("Waiting for commands...");
  Serial.println("------------------------");
}

void loop() {
  if (Serial.available() > 0) {
    // Read the command
    char cmd = Serial.read();
    
    // Clear any remaining bytes in buffer
    while (Serial.available() > 0) {
      Serial.read();
    }
    
    if (DEBUG_MODE) {
      Serial.print("Received command: '");
      Serial.print(cmd);
      Serial.println("'");
    }
    
    // Process the command
    if (cmd == '1') {
      // Tumor detected - TURN LED ON SOLID
      ledState = '1';
      digitalWrite(LED_PIN, HIGH);
      
      if (DEBUG_MODE) {
        Serial.println("========== TUMOR DETECTED ==========");
        Serial.println("LED: ON (Solid)");
        Serial.println("====================================");
      }
    }
    else if (cmd == '0') {
      // No tumor - TURN LED OFF
      ledState = '0';
      digitalWrite(LED_PIN, LOW);
      
      if (DEBUG_MODE) {
        Serial.println("No tumor detected");
        Serial.println("LED: OFF");
      }
    }
    else if (cmd == '2') {
      // No brain detected - TURN LED OFF
      ledState = '2';
      digitalWrite(LED_PIN, LOW);
      
      if (DEBUG_MODE) {
        Serial.println("No brain detected");
        Serial.println("LED: OFF");
      }
    }
    else {
      // Unknown command
      if (DEBUG_MODE) {
        Serial.print("Unknown command: ");
        Serial.println(cmd);
      }
    }
  }
  
  // REMOVE THE HEARTBEAT BLINK - Keep LED solid when tumor detected
  // Only add a slow blink when idle (optional)
  static unsigned long lastBlink = 0;
  
  if (ledState == '0' && millis() - lastBlink > 5000) {
    // Very slow heartbeat (5 seconds) only when idle
    digitalWrite(LED_PIN, HIGH);
    delay(100);
    digitalWrite(LED_PIN, LOW);
    lastBlink = millis();
  }
}