from ultralytics import YOLO
import cv2

# Load your trained YOLO model
model = YOLO(r"C:\Users\alsto\Desktop\YOLO Model Testing\runs\detect\train3\weights\best.pt")  # Update path as needed

# Open default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Run prediction (pass BGR image)
    results = model.predict(source=frame, conf=0.65, save=False, stream=True)

    # Visualize results
    for result in results:
        # Draw boxes on the frame
        annotated_frame = result.plot()

        # Show the frame
        cv2.imshow("YOLO Live Detection", annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()