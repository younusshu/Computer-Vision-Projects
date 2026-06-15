import cv2
from ultralytics import YOLO

# আপনার ট্রেইন করা মডেলটি লোড করুন
model = YOLO('best_weight.pt')

# OpenCV এর ডিফল্ট ফেস ডিটেকশন মডেল (Haar Cascade) লোড করা
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ওয়েবক্যাম ওপেন করা
cap = cv2.VideoCapture(0)

print("ক্যামেরা চালু হচ্ছে... বন্ধ করতে 'q' চাপুন।")

while True:
    success, frame = cap.read()
    if not success:
        print("ক্যামেরা থেকে ফ্রেম পাওয়া যাচ্ছে না!")
        break

    # ফেস ডিটেকশনের জন্য ছবিকে সাদাকালো (Grayscale) করে নেওয়া ভালো
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # মুখ খুঁজবে
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        # যদি কোনো মুখ না পাওয়া যায়
        cv2.putText(frame, "No Face Detected", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    else:
        # মুখ পাওয়া গেলে (একাধিক মুখ থাকলেও কাজ করবে)
        for (x, y, w, h) in faces:
            # মুখের চারপাশে একটি নীল রঙের বক্স আঁকা
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # মাস্ক আরও নিখুঁতভাবে বোঝার জন্য শুধু মুখের অংশটুকু (একটু জায়গা বাড়িয়ে) কেটে নেওয়া
            y1, y2 = max(0, y-20), min(frame.shape[0], y+h+20)
            x1, x2 = max(0, x-20), min(frame.shape[1], x+w+20)
            face_roi = frame[y1:y2, x1:x2]

            # শুধু মুখের ছবিটা YOLO মডেলের কাছে পাঠানো
            results = model(face_roi, verbose=False)

            top_class_id = results[0].probs.top1               
            confidence = results[0].probs.top1conf.item()      
            class_name = results[0].names[top_class_id]        

            # রেজাল্ট অনুযায়ী লেখা ও কালার সেট করা
            if class_name == 'WithMask':
                color = (0, 255, 0)  # Green
                label = f"Mask ON: {confidence*100:.1f}%"
            else:
                color = (0, 0, 255)  # Red
                label = f"NO Mask: {confidence*100:.1f}%"

            # মুখের ঠিক উপরে লেখাটি দেখানো
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    # ভিডিও স্ক্রিনে দেখানো
    cv2.imshow("Face Mask Detection", frame)

    # 'q' বাটন চাপলে ভিডিও বন্ধ হয়ে যাবে
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()