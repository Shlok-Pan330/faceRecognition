import cv2

# Load official OpenCV YuNet detector and SFace recognizer
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

cap = cv2.VideoCapture(0)
print("Press 'p' (inside the video window) to print your 128-number face signature, or 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            x, y, box_w, box_h = map(int, face[:4])
            cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)

    cv2.imshow("Phase 2 - OpenCV Face Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('p') and faces is not None:
        # Align face and extract 128-number embedding
        aligned_face = recognizer.alignCrop(frame, faces[0])
        face_feature = recognizer.feature(aligned_face)
        print("\n--- 128-D Face Signature (First 10 values) ---")
        print(face_feature[0][:10])
        print(f"Total numbers in signature: {face_feature.shape[1]}\n")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
