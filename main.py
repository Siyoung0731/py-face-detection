import cv2

# 1. 얼굴 탐지 모델 불러오기
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 2. 웹캠 연결
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠을 열 수 없습니다.")
    exit()

while True:
    # 3. 웹캠에서 프레임 가져오기
    ret, frame = cap.read()

    if not ret:
        print("영상 프레임을 가져올 수 없습니다.")
        break

    # 4. 컬러 이미지를 흑백으로 변환
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. 얼굴 탐지
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    # 6. 탐지된 얼굴에 사각형 표시
    for x, y, w, h in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 7. 얼굴 개수 표시
    cv2.putText(
        frame,
        f"Face Count: {len(faces)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    # 8. 영상 출력
    cv2.imshow("Face Detection", frame)

    # ESC 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == 27:
        break

# 9. 자원 해제
cap.release()
cv2.destroyAllWindows()
