import cv2
import uuid
import json
import urllib.request
import urllib.error

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "faces"

def qdrant_request(method, endpoint, data=None):
    url = f"{QDRANT_URL}{endpoint}"
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

# Create the collection once if it doesn't exist yet
try:
    qdrant_request("GET", f"/collections/{COLLECTION_NAME}")
except urllib.error.HTTPError as e:
    if e.code == 404:
        qdrant_request("PUT", f"/collections/{COLLECTION_NAME}", {
            "vectors": {"size": 128, "distance": "Cosine"}
        })
    else:
        raise

# Load OpenCV YuNet detector & SFace recognizer
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

name = input("Enter the person's name to register: ").strip()
cap = cv2.VideoCapture(0)
print(f"Look at the camera and press 's' (inside the video window) to save {name}...")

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

    cv2.putText(frame, "Press 's' to Save | 'q' to Quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Phase 3 - Register to Qdrant", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        if faces is not None and len(faces) == 1:
            aligned = recognizer.alignCrop(frame, faces[0])
            vector = recognizer.feature(aligned).flatten().tolist()

            qdrant_request("PUT", f"/collections/{COLLECTION_NAME}/points?wait=true", {
                "points": [
                    {
                        "id": str(uuid.uuid4()),
                        "vector": vector,
                        "payload": {"name": name}
                    }
                ]
            })
            print(f"Success! Saved '{name}' into Qdrant!")
            break
        elif faces is not None and len(faces) > 1:
            print("Multiple faces detected! Make sure only one person is in front of the camera.")
        else:
            print("No face detected. Adjust lighting and try again.")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
