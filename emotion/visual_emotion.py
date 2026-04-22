from fer.fer import FER
import cv2
import torch

detector = FER(mtcnn=True)

def get_visual_emotion(video_path, fps=2):
    cap = cv2.VideoCapture(video_path)
    original_fps = cap.get(cv2.CAP_PROP_FPS)

    interval = int(original_fps // fps)
    emotions = []

    frame_idx = 0
    success, frame = cap.read()

    while success:
        if frame_idx % interval == 0:
            result = detector.detect_emotions(frame)

            if result:
                emo = result[0]["emotions"]
                score = max(emo.values())  # strongest emotion
            else:
                score = 0.0

            emotions.append(score)

        success, frame = cap.read()
        frame_idx += 1

    cap.release()
    return torch.tensor(emotions)