深度学习目标检测算法yolov8训练道路垃圾识别数据集 识别检测路面道路垃圾检测构建基于深度学习卷积神经网络Yolov8的识别

仅提供一种学习方式 仅供同学参考。
@[toc]
以下文字及代码仅供参考。

道路垃圾识别数据集  18类 共7542张图片，xml和txt标签；

![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/5c39c604e32b489aabb0b138285aeb6f.png)

YOLO道路垃圾识别系统介绍

![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/986bcf7144484150a6890e4f7d621f8d.png)

系统概述
名称：YOLO道路垃圾识别系统
 图片数量：7542张
 标注格式：XML和TXT（支持YOLO格式）
 类别：Plastic Bottle, Face Mask, PaperBag, Plastic Cup, Paper Cup, Cardboard, Peel, Cans, Plastic Wrapper, Paperboard, Styrofoam, Tetra Pack, Colored Glass Bottles, Plastic Bag, Rags, Pile of Leaves, Glass Bottle

 用途：用于路面垃圾识别，垃圾检测，目标检测，适用于Python环境下的机器学习、深度学习项目，特别适合使用YOLO进行目标检测。
 
数据集特点
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/71817876782247dd874037a00d25634b.png)


规模：包含7542张高分辨率图像，每张图像都带有详细的标注信息。
多样性：图像涵盖了不同的光照条件、天气状况、背景环境以及垃圾种类，以确保模型能够适应多样的实际场景。
标注质量：自己手工手动标注，确保了高质量的训练数据。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f2baede69e5d429d998c9944c1952772.png)



以下是使用 **YOLOv8** 进行道路垃圾识别的完整流程，涵盖数据准备、模型训练、推理和性能评估。我们将使用 Ultralytics 提供的 YOLOv8 框架。

---

### **1. 环境搭建**

#### 安装依赖

```bash
# 创建虚拟环境（可选）
conda create -n road_garbage_detection python=3.8
conda activate road_garbage_detection

# 安装 PyTorch 和 torchvision
pip install torch torchvision

# 安装 YOLOv8
pip install ultralytics
```

---

### **2. 数据准备**

假设你的数据集已经按照 YOLO 格式标注，并且划分为了训练集和验证集。文件结构如下：

```
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
```

创建一个 `data.yaml` 文件，用于描述数据集路径和类别信息：

```yaml
# data.yaml
train: dataset/images/train
val: dataset/images/val

nc: 17  # 类别数量
names: ['Plastic Bottle', 'Face Mask', 'PaperBag', 'Plastic Cup', 'Paper Cup', 'Cardboard', 'Peel', 'Cans', 'Plastic Wrapper', 'Paperboard', 'Styrofoam', 'Tetra Pack', 'Colored Glass Bottles', 'Plastic Bag', 'Rags', 'Pile of Leaves', 'Glass Bottle']  # 类别名称
```

---

### **3. 模型训练**

#### 开始训练

运行以下命令开始训练：

```bash
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=100 imgsz=640 batch=16 name=road_garbage_detection
```

- `task=detect`: 指定任务为目标检测。
- `mode=train`: 指定模式为训练。
- `model=yolov8n.pt`: 使用 YOLOv8 的小型预训练模型（适合小数据集）。
- `data=data.yaml`: 数据集配置文件。
- `epochs=100`: 训练轮数。
- `imgsz=640`: 输入图像大小。
- `batch=16`: 批量大小。
- `name=road_garbage_detection`: 训练结果保存目录。

---

### **4. 模型推理**

#### 单张图片推理

训练完成后，可以使用以下命令对单张图片进行推理：

```bash
yolo task=detect mode=predict model=runs/detect/road_garbage_detection/weights/best.pt source=dataset/images/val/image_001.jpg imgsz=640 conf=0.25
```

- `model`: 使用训练好的模型权重。
- `source`: 输入图像路径。
- `imgsz=640`: 输入图像大小。
- `conf=0.25`: 置信度阈值。

推理结果会保存在 `runs/detect/predict/` 文件夹中。

#### 批量推理

如果需要对多张图片或视频进行批量推理，可以将 `source` 参数设置为文件夹路径或视频路径：

```bash
# 对文件夹中的所有图片进行推理
yolo task=detect mode=predict model=runs/detect/road_garbage_detection/weights/best.pt source=dataset/images/val/ imgsz=640 conf=0.25

# 对视频进行推理
yolo task=detect mode=predict model=runs/detect/road_garbage_detection/weights/best.pt source=video.mp4 imgsz=640 conf=0.25
```

---

### **5. 性能评估**

运行以下命令对验证集进行性能评估：

```bash
yolo task=detect mode=val model=runs/detect/road_garbage_detection/weights/best.pt data=data.yaml imgsz=640
```

评估结果包括 mAP（mean Average Precision）、Precision、Recall 等指标，保存在 `runs/detect/road_garbage_detection/` 文件夹中。

---

### **6. 构建 GUI 应用程序**

使用 PyQt5 构建一个简单的 GUI 应用程序，用于加载图像、运行检测并显示结果。

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QPixmap
from PIL import Image, ImageQt
from ultralytics import YOLO

class DetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO('runs/detect/road_garbage_detection/weights/best.pt')

    def initUI(self):
        self.setWindowTitle("道路垃圾识别系统")
        self.setGeometry(100, 100, 800, 600)

        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setText("请选择一张图片进行检测")
        self.image_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image_label)

        self.load_button = QPushButton("加载图像", self)
        self.load_button.clicked.connect(self.load_image)
        layout.addWidget(self.load_button)

        self.detect_button = QPushButton("检测垃圾", self)
        self.detect_button.clicked.connect(self.detect_garbage)
        layout.addWidget(self.detect_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_name:
            self.image_path = file_name
            pixmap = QPixmap(file_name)
            self.image_label.setPixmap(pixmap.scaled(640, 640))

    def detect_garbage(self):
        if hasattr(self, 'image_path'):
            results = self.model(self.image_path)
            img_with_boxes = results[0].plot()  # 获取带有检测框的结果图像

            # 将结果转换为 QImage 并显示
            height, width, channel = img_with_boxes.shape
            bytes_per_line = 3 * width
            q_img = ImageQt.Image.fromarray(img_with_boxes).convert("RGB").rgbSwapped()
            self.image_label.setPixmap(QPixmap.fromImage(q_img))
        else:
            self.image_label.setText("请先加载一张图片")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = DetectionApp()
    window.show()
    sys.exit(app.exec_())
```

这个应用程序允许用户通过 GUI 加载图像并运行垃圾检测，展示带有检测框的图像。

---

### **7. 总结**

以上步骤涵盖了从数据准备到模型训练、推理以及构建 GUI 应用程序的完整流程。利用 YOLOv8 强大的目标检测能力，您可以高效地实现基于无人机视角的道路垃圾识别与分析。
