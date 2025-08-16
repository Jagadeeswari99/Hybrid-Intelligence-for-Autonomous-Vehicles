from ultralytics import YOLO

print("🚀 Training YOLOv8 for Perception...")
model = YOLO("yolov8n.pt")

results = model.train(
    data=yaml_path,
    epochs=3,
    batch=8,
    imgsz=320,
    device="cpu"
)

model.save("/content/yolov8_perception_model.pt")
print("✅ YOLOv8 Training Complete!")
