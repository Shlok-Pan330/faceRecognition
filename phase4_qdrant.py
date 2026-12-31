import cv2
import json
import urllib.request

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "faces"
COSINE_THRESHOLD = 0.363

def qdrant_search(vector):
    url = f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/query"
    body = json.dumps({
        "query": vector,
        "limit": 1,
        "with_payload": True
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["result"]["points"]

detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

cap = cv2.VideoCapture(0)
print("Starting live recognition... Press 'q' in the video window to quit.")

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
            aligned = recognizer.alignCrop(frame, face)
            live_vector = recognizer.feature(aligned).flatten().tolist()

            hits = qdrant_search(live_vector)

            if hits and hits[0]["score"] >= COSINE_THRESHOLD:
                name = hits[0]["payload"]["name"]
                label = f"{name} ({hits[0]['score']:.2f})"
                color = (0, 255, 0)  # Green for recognized
            else:
                score = hits[0]["score"] if hits else 0.0
                label = f"Unknown ({score:.2f})"
                color = (0, 0, 255)  # Red for unknown

            cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), color, 2)
            cv2.rectangle(frame, (x, y + box_h - 30), (x + box_w, y + box_h), color, cv2.FILLED)
            cv2.putText(frame, label, (x + 6, y + box_h - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Phase 4 - Live Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
