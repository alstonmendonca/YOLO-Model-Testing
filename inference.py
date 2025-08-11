from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO(r"C:\Users\alsto\Desktop\Yolo v8 Train3 best.pt")  # try a smaller model for speed
    model.to("cuda")
    print("Model device:", model.device)
    results = model.train(
        data="data.yaml",
        epochs=50,          # try 10–20 epochs to benchmark
        imgsz=512,          # smaller image size to speed up
        device=0            # force GPU
    )

if __name__ == "__main__":
    main()
