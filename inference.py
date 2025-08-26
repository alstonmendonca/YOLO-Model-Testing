from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO(r"yolov8m.pt")  # try a smaller model for speed
    model.to("cuda")
    print("Model device:", model.device)
    results = model.train(
        data="data.yaml",
        epochs=80,          # try 10–20 epochs to benchmark
        imgsz=512,          # smaller image size to speed up
        device=0,            # force GPU
        patience=20    
    )

if __name__ == "__main__":
    main()
