
from ultralytics import YOLO

model = YOLO(r'D:\Project\ai_class\source\car_person1\runs\detect\runs\detect\yolo11_vp\weights\best.pt')

results = model.predict(
    source='test.jpg',
    conf=0.25, #置信度阈值，低于此值的检测框会被过滤
    iou=0.45, # NMS去重阈值
    save=True, #保存标注结果图
    device='cpu',
)

for r in results:
    for box in r.boxes:
        cls = int(box.cls)
        conf = float(box.conf)
        name = model.names[cls]
        print(f"检测到：{name}，置信度：{conf:.2f}")