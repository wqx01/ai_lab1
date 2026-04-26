from ultralytics import YOLO

model = YOLO('yolo11n.pt')

results = model.train(
    data='data.yaml',
    epochs=10, # CPU训练建议10轮，约30-60分钟
    imgsz=416, #降低分辨率以加快CPU训练速度
    batch=4, # CPU训练batch设小一点
    device='', #无GPU则使用CPU
    workers=2,
    project='runs/detect',
    name='yolo11_vp',
    val=True,
)

print("训练完成！权重保存于:", results.save_dir)
