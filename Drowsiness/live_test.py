import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time
import platform

# অ্যালার্ম সাউন্ডের জন্য
if platform.system() == 'Windows':
    import winsound
else:
    import os

# ১. মডেল এবং ডিভাইস সেটআপ
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# আপনার সেভ করা মডেল অনুযায়ী ক্লাস সংখ্যা এবং নাম
NUM_CLASSES = 4
CLASS_NAMES = ['Closed_Eyes', 'No_yawn', 'Open_Eyes', 'Yawn'] 

def load_model(model_path):
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, NUM_CLASSES)
    )
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model = model.to(device)
    model.eval()
    return model

# ⚠️ আপনার মডেল ফাইলের পাথ
MODEL_PATH = 'best_resnet50_drowsiness.pth' 
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ২. ইমেজ ট্রান্সফর্মেশন
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def play_alarm():
    if platform.system() == 'Windows':
        winsound.Beep(1000, 500) # উইন্ডোজে বীপ সাউন্ড
    else:
        os.system('play -nq -t alsa synth 0.5 sine 1000')

# ৩. OpenCV-এর বিল্ট-ইন ফেস ডিটেক্টর লোড করা (MediaPipe এর বদলে)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ৪. লাইভ ক্যামেরা চালু করা
cap = cv2.VideoCapture(0)

# ৫. বিভিন্ন ভেরিয়েবল এবং টাইমার সেটআপ
closed_start_time = None
no_face_start_time = None

# টেম্পোরাল ফিল্টারিং বা স্মুথিং-এর জন্য
prediction_history = []
HISTORY_LENGTH = 15 # কতগুলো ফ্রেমের প্রেডিকশন গড় করব

print("📷 Camera starting with OpenCV Face Tracking & Smoothing... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    # OpenCV ফেস ডিটেকশনের জন্য সাদাকালো (Grayscale) ছবি প্রয়োজন হয়
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # মুখ খোঁজা
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
    
    face_found = False

    if len(faces) > 0:
        face_found = True
        no_face_start_time = None # মুখ পাওয়া গেলে টাইমার রিসেট
        
        # প্রথম মুখটি নেওয়া
        x, y, w, h = faces[0]
        
        # মুখের চারদিকে একটি বক্স আঁকা
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)
        cv2.putText(frame, "Face Tracked", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # শুধু মুখটুকু কেটে (Crop) মডেলের কাছে পাঠানো
        face_crop = rgb_frame[y:y+h, x:x+w]
        pil_img = Image.fromarray(face_crop)
        input_tensor = transform(pil_img).unsqueeze(0).to(device)

        # মডেল প্রেডিকশন
        with torch.no_grad():
            output = model(input_tensor)
            _, pred = torch.max(output, 1)
            raw_label = CLASS_NAMES[pred.item()]

        # ৬. টেম্পোরাল স্মুথিং (Temporal Smoothing)
        prediction_history.append(raw_label)
        if len(prediction_history) > HISTORY_LENGTH:
            prediction_history.pop(0)

        # সবচেয়ে বেশি আসা ক্লাসটি খুঁজে বের করা
        smoothed_label = max(set(prediction_history), key=prediction_history.count)

        # লজিক চেক ও স্ট্যাটাস নির্ধারণ
        status = "Active & Focused"
        color = (0, 255, 0) # সবুজ
        
        if smoothed_label == 'Closed_Eyes' or smoothed_label == 'Yawn':
            status = "Sleepy Warning"
            color = (0, 165, 255) # কমলা
            
            if closed_start_time is None:
                closed_start_time = time.time()
                
            elapsed_time = time.time() - closed_start_time
            
            # যদি ৩ সেকেন্ডের বেশি চোখ বন্ধ থাকে
            if elapsed_time >= 3.0:
                status = "ALARM: WAKE UP!"
                color = (0, 0, 255) # লাল
                cv2.putText(frame, status, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
                play_alarm()
            else:
                cv2.putText(frame, f"{status}: {elapsed_time:.1f}s", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        else:
            # চোখ খোলা অবস্থায় টাইমার রিসেট করা
            closed_start_time = None
            cv2.putText(frame, f"Status: {status}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # ৭. মাথা নিচু করার লজিক (Face Not Found)
    if not face_found:
        closed_start_time = None
        prediction_history = [] # মুখ না থাকলে স্মুথিং হিস্টোরিও রিসেট
        
        if no_face_start_time is None:
            no_face_start_time = time.time()
            
        lost_time = time.time() - no_face_start_time
        cv2.putText(frame, f"Face Not Found: {lost_time:.1f}s", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        
        # যদি ৩ সেকেন্ড মুখ না দেখা যায়
        if lost_time >= 3.0:
            cv2.putText(frame, "ALERT: DRIVER DISTRACTED!", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)
            play_alarm()

    cv2.putText(frame, "Press 'q' to Quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow('Advanced Drowsiness Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()