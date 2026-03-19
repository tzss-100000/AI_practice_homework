import cv2
import time
import numpy as np
from deepface import DeepFace

session_faces = []
next_person_id = 1

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm == 0 or b_norm == 0:
        return 1.0

    sim = np.dot(a, b) / (a_norm * b_norm)
    return 1.0 - float(sim)


def match_or_register_face(embedding: np.ndarray) -> str:
    global next_person_id, session_faces

    if len(session_faces) == 0:
        new_id = f"Person_{next_person_id}"
        next_person_id += 1
        session_faces.append({
            "id": new_id,
            "embedding": embedding,
            "last_seen": time.time()
        })
        return new_id

    best_idx = -1
    best_dist = 999.0

    for i, item in enumerate(session_faces):
        dist = cosine_distance(embedding, item["embedding"])
        if dist < best_dist:
            best_dist = dist
            best_idx = i

    if best_dist < 0.68:
        old_emb = session_faces[best_idx]["embedding"]
        session_faces[best_idx]["embedding"] = 0.7 * old_emb + 0.3 * embedding
        session_faces[best_idx]["last_seen"] = time.time()
        return session_faces[best_idx]["id"]

    new_id = f"Person_{next_person_id}"
    next_person_id += 1
    session_faces.append({
        "id": new_id,
        "embedding": embedding,
        "last_seen": time.time()
    })
    return new_id


def cleanup_old_faces(max_idle_seconds: float = 30.0):
    global session_faces
    now = time.time()
    session_faces = [
        x for x in session_faces
        if now - x["last_seen"] <= max_idle_seconds
    ]


def analyze_frame(frame_bgr):
    results = []
    try:
        analyses = DeepFace.analyze(
            img_path=frame_bgr,
            actions=["age", "gender", "emotion"],
            detector_backend="opencv",
            enforce_detection=False,
            silent=True
        )
        if isinstance(analyses, dict):
            analyses = [analyses]
    except Exception as e:
        print("[analyze error]", e)
        analyses = []
    try:
        reps = DeepFace.represent(
            img_path=frame_bgr,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False,
            align=True
        )
        if isinstance(reps, dict):
            reps = [reps]
    except Exception as e:
        print("[represent error]", e)
        reps = []
    rep_used = [False] * len(reps)

    for ana in analyses:
        region = ana.get("region", {})
        ax = int(region.get("x", 0))
        ay = int(region.get("y", 0))
        aw = int(region.get("w", 0))
        ah = int(region.get("h", 0))

        acx = ax + aw / 2.0
        acy = ay + ah / 2.0

        best_j = -1
        best_d2 = 1e18

        for j, rep in enumerate(reps):
            if rep_used[j]:
                continue

            rregion = rep.get("facial_area", {})
            rx = int(rregion.get("x", 0))
            ry = int(rregion.get("y", 0))
            rw = int(rregion.get("w", 0))
            rh = int(rregion.get("h", 0))

            rcx = rx + rw / 2.0
            rcy = ry + rh / 2.0

            d2 = (acx - rcx) ** 2 + (acy - rcy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_j = j

        person_id = "Unknown"

        if best_j != -1:
            rep_used[best_j] = True
            embedding = np.asarray(reps[best_j]["embedding"], dtype=np.float32)
            person_id = match_or_register_face(embedding)

        gender = str(ana.get("dominant_gender", "Unknown"))
        emotion = str(ana.get("dominant_emotion", "Unknown"))
        age = ana.get("age", "?")

        results.append({
            "x": ax, "y": ay, "w": aw, "h": ah,
            "age": age,
            "gender": gender,
            "emotion": emotion,
            "person_id": person_id
        })

    return results


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查摄像头是否可用。")

    frame_count = 0
    last_results = []
    prev_time = time.time()

    print("按q退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取摄像头失败。")
            break

        frame_count += 1

        if frame_count % 6 == 0:
            cleanup_old_faces()
            last_results = analyze_frame(frame)
            
        for r in last_results:
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]

            if w > 0 and h > 0:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            line1 = f"ID: {r['person_id']}"
            line2 = f"Emotion: {r['emotion']}"
            line3 = f"Age: {r['age']}"
            line4 = f"Gender: {r['gender']}"

            text_y = y - 45
            if text_y < 20:
                text_y = y + h + 20

            cv2.putText(frame, line1, (x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, line2, (x, text_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(frame, line3, (x, text_y + 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
            cv2.putText(frame, line4, (x, text_y + 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Real-time Face Analysis", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()