import mediapipe as mp
import cv2
import time




BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode= mp.tasks.vision.RunningMode


options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path="/Users/saiteja/Desktop/AI_agents/Face_detector/models/blaze_face_short_range.tflite"),
    running_mode=VisionRunningMode.VIDEO,
    min_detection_confidence=0.5,
)

cap = cv2.VideoCapture(1)

with FaceDetector.create_from_options(options) as detector:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        frame_timestamp_ms = int(time.time() * 1000)

        detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        for detection in detection_result.detections:
            bbox = detection.bounding_box
            start_point = (bbox.origin_x, bbox.origin_y)
            end_point = (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height)
            cv2.rectangle(frame, start_point, end_point, (0, 255, 0), 2)

        cv2.imshow("Face_Detection", frame)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()
