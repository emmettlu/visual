# YOLOv5 Gesture Detection System

一个基于 YOLOv5 的手势检测系统，提供完整的训练、推理和 PyQt5 GUI 界面。

## 🚀 功能特性

- **图片检测**: 上传图片文件进行手势检测
- **实时摄像头检测**: 通过摄像头进行实时手势识别
- **视频检测**: 加载 MP4 视频文件进行检测
- **模型训练**: 支持自定义数据集的模型训练
- **PyQt5 GUI**: 友好的图形化界面
- **多卡分布式训练**: 支持 DDP 分布式训练

## 📋 系统需求

- Python 3.8+（推荐 Python 3.10）
- CUDA 11.0+（可选，用于 GPU 加速）
- PyTorch 2.0+
- 最少 4GB RAM
- 摄像头或视频文件（用于检测功能）

## 🔧 安装

### 1. 安装 uv（推荐）

首先安装 uv 包管理器：

```bash
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 克隆并设置项目

```bash
cd path/to/your/project
uv sync
```

### 3. 激活虚拟环境

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

## 📚 使用方法

### 启动 GUI 应用

```bash
python window.py
```

### 训练模型

基础训练：

```bash
python train.py --data data/data.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --epochs 100 --batch-size 4
```

常用参数：

```bash
python train.py \
    --data data/data.yaml \
    --cfg models/yolov5s.yaml \
    --weights yolov5s.pt \
    --epochs 300 \
    --batch-size 16 \
    --img 640 \
    --device 0 \
    --name gesture_model
```

### 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 数据集配置文件 | `data/data.yaml` |
| `--cfg` | 模型配置文件 | `models/yolov5s.yaml` |
| `--weights` | 预训练权重 | `yolov5s.pt` |
| `--epochs` | 训练轮数 | 300 |
| `--batch-size` | 批大小 | 4 |
| `--img` | 输入图像大小 | 640 |
| `--device` | GPU 设备 | `0` |
| `--name` | 实验名称 | `exp` |
| `--resume` | 恢复训练 | - |
| `--evolve` | 超参数进化 | - |

## 📁 项目结构

```
visual/
├── train.py              # 训练脚本
├── window.py             # GUI 应用
├── pyproject.toml        # uv 项目配置
├── .python-version       # Python 版本配置
├── .gitignore           # Git 忽略文件
├── README.md            # 项目说明
├── models/              # 模型配置文件
├── utils/               # 工具函数
├── data/                # 数据集配置
├── runs/                # 训练输出结果
├── images/              # 项目所需图片资源
│   └── tmp/            # 临时输出文件
└── weights/             # 预训练权重
```

## 🎨 GUI 界面使用

启动 GUI 应用后，主界面有以下功能：

### 图片检测标签页

1. 点击 "上传图片" 按钮选择图片文件
2. 应用会自动缩放图片到 480x480
3. 左侧显示原始图片，右侧显示检测结果
4. 支持格式：JPG, PNG, TIFF, JPEG

### 摄像头检测标签页

1. 点击 "打开摄像头" 启动实时检测
2. 实时显示摄像头画面和检测结果
3. 点击 "关闭摄像头" 停止检测

### 视频检测标签页

1. 点击 "打开视频" 选择 MP4 视频文件
2. 应用会逐帧检测视频
3. 实时显示检测结果
4. 可以重置和关闭视频

## 🔍 检测参数配置

默认检测参数（可在代码中修改）：

```python
imgsz = [640, 640]        # 推理图像大小
conf_thres = 0.25         # 置信度阈值
iou_thres = 0.45          # NMS IOU 阈值
max_det = 1000            # 最大检测数
```

## 💾 数据集准备

创建数据集配置文件 `data/data.yaml`：

```yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test

nc: 5  # 类别数
names: ['gesture1', 'gesture2', 'gesture3', 'gesture4', 'gesture5']
```

### 数据集结构

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

## 🛠️ 开发相关

### 安装开发依赖

```bash
uv sync --all-extras
```

### 运行测试

```bash
pytest tests/
```

### 代码格式化

```bash
black train.py window.py
```

## 📦 可选功能

### 安装 Weights & Biases 支持

```bash
uv pip install -e ".[wandb]"
```

然后在训练时使用：

```bash
python train.py --data data/data.yaml --upload_dataset --entity your-entity
```

### 安装 TTS（语音播报）功能

```bash
uv pip install -e ".[tts]"
```

## ⚠️ 常见问题

### 1. 找不到模型文件

确保预训练权重文件存在于 `runs/train/exps/weights/best.pt`

```bash
python -c "from utils.torch_utils import select_device; print(select_device('0'))"
```

### 2. 摄像头无法打开

- 检查摄像头是否被其他应用占用
- 确保有摄像头访问权限
- 修改 `window.py` 中的 `vid_source = '0'` 为其他摄像头 ID

### 3. GPU 内存不足

减小批大小：

```bash
python train.py --batch-size 2 --img 416
```

或使用 CPU：

```bash
python train.py --device cpu
```

## 📝 许可证

GPL-3.0 License

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

chenming

## 📚 相关资源

- [YOLOv5 官方项目](https://github.com/ultralytics/yolov5)
- [PyTorch 文档](https://pytorch.org/docs/)
- [PyQt5 文档](https://doc.qt.io/qtforpython-5/)
- [uv 项目管理器](https://github.com/astral-sh/uv)

## 🔄 更新日志

### v0.1.0 (2024)

- ✅ 初始版本
- ✅ 支持图片、摄像头、视频检测
- ✅ PyQt5 GUI 界面
- ✅ uv 项目配置