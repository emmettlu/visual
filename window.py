# -*- coding: utf-8 -*-
"""
-------------------------------------------------
Project Name: yolov5-jungong
File Name: window.py.py
Author: chenming
Create Date: 2021/11/8
Description：图形化界面，可以检测摄像头、视频和图片文件
-------------------------------------------------
"""

# 应该在界面启动的时候就将模型加载出来，设置tmp的目录来放中间的处理结果
import argparse
import os
import os.path as osp
import queue
import shutil
import sys
import threading
import time as pytime
import urllib.request
import winsound
from pathlib import Path

import cv2
import PyQt5.QtCore
import pythoncom
import pyttsx3
import torch
import torch.backends.cudnn as cudnn
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *

FILE = Path(__file__).resolve()
PROJECT_ROOT = FILE.parents[0]
VENDORED_YOLO_ROOT = PROJECT_ROOT / "vendor" / "yolov5"
ROOT = VENDORED_YOLO_ROOT if VENDORED_YOLO_ROOT.exists() else PROJECT_ROOT  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # prefer vendored YOLOv5 on PATH
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # keep project modules importable
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadStreams
from utils.general import (
    LOGGER,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    strip_optimizer,
    xyxy2xywh,
)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, time_sync


def ensure_python_314():
    """校验当前解释器版本是否为 Python 3.14"""
    required_version = (3, 14)
    current_version = sys.version_info[:2]
    if current_version != required_version:
        raise RuntimeError(
            f"当前 Python 版本为 {current_version[0]}.{current_version[1]}, 需要使用 Python 3.14 运行 GUI. "
            "请切换解释器后重试."
        )


def prepare_model_weights(project_root: Path, yolo_root: Path):
    """准备模型权重: 优先 best.pt, 其次本地 yolov5s.pt, 最后尝试从 URL 下载到本地."""
    best_weights = project_root / "runs" / "train" / "exps" / "weights" / "best.pt"
    if best_weights.exists():
        return str(best_weights)

    local_yolov5s = yolo_root / "yolov5s.pt"
    if local_yolov5s.exists():
        return str(local_yolov5s)

    fallback_url = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt"
    try:
        local_yolov5s.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(fallback_url, timeout=60) as response, open(local_yolov5s, "wb") as f:
            shutil.copyfileobj(response, f)

        if local_yolov5s.exists() and local_yolov5s.stat().st_size > 100_000:
            print(f"✅ 已下载默认权重: {local_yolov5s}")
            return str(local_yolov5s)

        print("⚠️ 默认权重下载结果异常，文件大小不合法。")
    except Exception as e:
        print(f"⚠️ 默认权重下载失败: {e}")

    return None


# 添加一个关于界面
# 窗口主类
class MainWindow(QTabWidget):
    # 基本配置不动，然后只动第三个界面
    def __init__(self):
        # 初始化界面
        super().__init__()
        self.setWindowTitle("手势检测系统")
        self.resize(1200, 800)
        self.setWindowIcon(QIcon("images/UI/hand.jpg"))
        # 图片读取进程
        self.output_size = 480
        self.img2predict = ""
        self.device = "cpu"
        # # 初始化视频读取线程
        self.vid_source = "0"  # 初始设置为摄像头
        self.stopEvent = threading.Event()
        self.webcam = True
        self.stopEvent.clear()

        # 语音播报（一次一实例模式）
        self.tts_enabled = False
        self.tts_ready = False
        self.tts_user_enabled = True
        self.tts_last_error = ""
        self.tts_toggle_btn = None
        self.tts_test_btn = None
        self.tts_runtime_lock = threading.Lock()
        self.last_spoken_label = ""
        self.last_spoken_time = 0.0
        self._init_tts()

        selected_weights = prepare_model_weights(PROJECT_ROOT, ROOT)
        if selected_weights:
            self.model = self.model_load(weights=selected_weights, device=self.device)  # todo 指明模型加载的位置的设备
        else:
            self.model = None
            print("⚠️ 未找到可用模型权重，GUI 将启动，但检测功能不可用。")
        self.initUI()
        self.reset_vid()

    """
    ***模型初始化***
    """

    @torch.no_grad()
    def model_load(
        self,
        weights="",  # model.pt path(s)
        device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
    ):
        device = select_device(device)
        half &= device.type != "cpu"  # half precision only supported on CUDA
        device = select_device(device)
        model = DetectMultiBackend(weights, device=device, dnn=dnn)
        stride, names, pt, jit, onnx = model.stride, model.names, model.pt, model.jit, model.onnx
        # Half
        half &= pt and device.type != "cpu"  # half precision only supported by PyTorch on CUDA
        if pt:
            model.model.half() if half else model.model.float()
        print("模型加载完成!")
        return model

    def _init_tts(self):
        """初始化语音播报可用性（只做探测，不持有长期引擎）"""
        self.tts_last_error = ""
        try:
            pythoncom.CoInitialize()
            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
            voices = engine.getProperty("voices") or []
            if voices:
                selected_voice = None
                for v in voices:
                    v_name = (getattr(v, "name", "") or "").lower()
                    v_id = (getattr(v, "id", "") or "").lower()
                    if "chinese" in v_name or "huihui" in v_name or "zh" in v_id:
                        selected_voice = v
                        break
                if selected_voice is None:
                    selected_voice = voices[0]
                engine.setProperty("voice", selected_voice.id)
                print(f"✅ 语音已选择: {getattr(selected_voice, 'name', 'unknown')} ({selected_voice.id})")
            engine.stop()
            self.tts_enabled = True
            self.tts_ready = True
            print("✅ 语音播报已启用（一次一实例模式）")
        except Exception as e:
            self.tts_enabled = False
            self.tts_ready = False
            self.tts_last_error = str(e)
            print(f"⚠️ 语音播报初始化失败: {e}")
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def _start_tts_thread(self):
        """兼容旧调用，当前模式无需常驻语音线程"""
        return

    def _speak_once(self, text, interrupt=False):
        """每次播报创建一次引擎实例，播报完成后销毁，避免 run loop 复用问题"""
        if not text or not self.tts_enabled or not self.tts_user_enabled:
            return
        with self.tts_runtime_lock:
            try:
                pythoncom.CoInitialize()
                engine = pyttsx3.init()
                engine.setProperty("rate", 180)
                voices = engine.getProperty("voices") or []
                if voices:
                    selected_voice = None
                    for v in voices:
                        v_name = (getattr(v, "name", "") or "").lower()
                        v_id = (getattr(v, "id", "") or "").lower()
                        if "chinese" in v_name or "huihui" in v_name or "zh" in v_id:
                            selected_voice = v
                            break
                    if selected_voice is None:
                        selected_voice = voices[0]
                    engine.setProperty("voice", selected_voice.id)
                if interrupt:
                    try:
                        engine.stop()
                    except Exception:
                        pass
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                self.tts_ready = True
                self.tts_last_error = ""
            except Exception as e:
                self.tts_last_error = str(e)
                self.tts_ready = False
                print(f"⚠️ 语音播报失败: {e}")
            finally:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _enqueue_speech(self, text):
        """异步触发一次播报实例"""
        threading.Thread(target=self._speak_once, args=(text, False), daemon=True).start()

    def speak_detection_result(self, label, conf=None):
        """按节流策略播报识别结果"""
        if not self.tts_enabled or not self.tts_user_enabled or not label:
            return
        now = pytime.time()
        if label == self.last_spoken_label and now - self.last_spoken_time < 1.5:
            return
        self.last_spoken_label = label
        self.last_spoken_time = now
        text = f"识别结果 {label}" if conf is None else f"识别结果 {label}，置信度 {conf:.2f}"
        self._enqueue_speech(text)

    def toggle_tts(self):
        """切换语音播报开关"""
        if not self.tts_enabled:
            msg = "当前语音引擎未就绪，无法切换语音播报"
            if self.tts_last_error:
                msg += f"\n错误信息: {self.tts_last_error}"
            QMessageBox.warning(self, "语音不可用", msg)
            return

        self.tts_user_enabled = not self.tts_user_enabled
        self.tts_toggle_btn.setText("语音播报：开" if self.tts_user_enabled else "语音播报：关")
        if self.tts_user_enabled:
            self._enqueue_speech("语音播报已开启")

    def test_tts(self):
        """手动测试语音播报链路"""
        if not self.tts_enabled or not self.tts_ready:
            msg = "当前语音引擎未就绪，请先检查环境"
            if self.tts_last_error:
                msg += f"\n错误信息: {self.tts_last_error}"
            QMessageBox.warning(self, "语音不可用", msg)
            return
        if not self.tts_user_enabled:
            QMessageBox.information(self, "语音已关闭", "请先开启语音播报开关，再进行测试")
            return

        try:
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass

        test_text = "This is a speech test. 这是语音播报测试。"
        threading.Thread(target=self._speak_once, args=(test_text, True), daemon=True).start()
        QMessageBox.information(self, "测试已发送", "已发送测试语音指令，请确认系统输出设备音量。")

    """
    ***界面初始化***
    """

    def initUI(self):
        # 图片检测子界面
        font_title = QFont("楷体", 16)
        font_main = QFont("楷体", 14)
        # 图片识别界面, 两个按钮，上传图片和显示结果
        img_detection_widget = QWidget()
        img_detection_layout = QVBoxLayout()
        img_detection_title = QLabel("图片识别功能")
        img_detection_title.setFont(font_title)
        mid_img_widget = QWidget()
        mid_img_layout = QHBoxLayout()
        self.left_img = QLabel()
        self.right_img = QLabel()
        self.left_img.setPixmap(QPixmap("images/UI/02.jpg"))
        self.right_img.setPixmap(QPixmap("images/UI/01.jpg"))
        self.left_img.setAlignment(Qt.AlignCenter)
        self.right_img.setAlignment(Qt.AlignCenter)
        mid_img_layout.addWidget(self.left_img)
        mid_img_layout.addStretch(0)
        mid_img_layout.addWidget(self.right_img)
        mid_img_widget.setLayout(mid_img_layout)
        up_img_button = QPushButton("上传图片")
        det_img_button = QPushButton("开始检测")
        up_img_button.clicked.connect(self.upload_img)
        det_img_button.clicked.connect(self.detect_img)
        up_img_button.setFont(font_main)
        det_img_button.setFont(font_main)
        up_img_button.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}"
        )
        det_img_button.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}"
        )
        img_detection_layout.addWidget(img_detection_title, alignment=Qt.AlignCenter)
        img_detection_layout.addWidget(mid_img_widget, alignment=Qt.AlignCenter)
        img_detection_layout.addWidget(up_img_button)
        img_detection_layout.addWidget(det_img_button)
        img_detection_widget.setLayout(img_detection_layout)

        # todo 视频识别界面
        # 视频识别界面的逻辑比较简单，基本就从上到下的逻辑
        vid_detection_widget = QWidget()
        vid_detection_layout = QVBoxLayout()
        vid_title = QLabel("视频检测功能")
        vid_title.setFont(font_title)
        self.vid_img = QLabel()
        self.vid_img.setPixmap(QPixmap("images/UI/02.jpeg"))
        vid_title.setAlignment(Qt.AlignCenter)
        self.vid_img.setAlignment(Qt.AlignCenter)
        self.webcam_detection_btn = QPushButton("摄像头实时监测")
        self.mp4_detection_btn = QPushButton("视频文件检测")
        self.vid_stop_btn = QPushButton("停止检测")
        self.tts_toggle_btn = QPushButton("语音播报：开")
        self.tts_test_btn = QPushButton("测试语音")
        self.webcam_detection_btn.setFont(font_main)
        self.mp4_detection_btn.setFont(font_main)
        self.vid_stop_btn.setFont(font_main)
        self.tts_toggle_btn.setFont(font_main)
        self.tts_test_btn.setFont(font_main)
        self.webcam_detection_btn.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}"
        )
        self.mp4_detection_btn.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}"
        )
        self.vid_stop_btn.setStyleSheet(
            "QPushButton{color:white}"
            "QPushButton:hover{background-color: rgb(2,110,180);}"
            "QPushButton{background-color:rgb(48,124,208)}"
            "QPushButton{border:2px}"
            "QPushButton{border-radius:5px}"
            "QPushButton{padding:5px 5px}"
            "QPushButton{margin:5px 5px}"
        )
        self.webcam_detection_btn.clicked.connect(self.open_cam)
        self.mp4_detection_btn.clicked.connect(self.open_mp4)
        self.vid_stop_btn.clicked.connect(self.close_vid)
        self.tts_toggle_btn.clicked.connect(self.toggle_tts)
        self.tts_test_btn.clicked.connect(self.test_tts)
        # 添加组件到布局上
        vid_detection_layout.addWidget(vid_title)
        vid_detection_layout.addWidget(self.vid_img)
        vid_detection_layout.addWidget(self.webcam_detection_btn)
        vid_detection_layout.addWidget(self.mp4_detection_btn)
        vid_detection_layout.addWidget(self.vid_stop_btn)
        vid_detection_layout.addWidget(self.tts_toggle_btn)
        vid_detection_layout.addWidget(self.tts_test_btn)
        vid_detection_widget.setLayout(vid_detection_layout)

        about_widget = QWidget()
        about_layout = QVBoxLayout()
        about_title = QLabel("")  # todo 修改欢迎词语
        about_title.setFont(QFont("楷体", 18))
        about_title.setAlignment(Qt.AlignCenter)
        about_img = QLabel()
        about_img.setPixmap(QPixmap("images/UI/02.jpeg"))
        about_img.setAlignment(Qt.AlignCenter)

        # label4.setText("<a href='https://oi.wiki/wiki/学习率的调整'>如何调整学习率</a>")
        label_super = QLabel()  # todo 更换作者信息
        label_super.setFont(QFont("楷体", 16))
        label_super.setOpenExternalLinks(True)
        # label_super.setOpenExternalLinks(True)
        label_super.setAlignment(Qt.AlignRight)
        about_layout.addWidget(about_title)
        about_layout.addStretch()
        about_layout.addWidget(about_img)
        about_layout.addStretch()
        about_layout.addWidget(label_super)
        about_widget.setLayout(about_layout)

        self.left_img.setAlignment(Qt.AlignCenter)
        self.addTab(img_detection_widget, "图片检测")
        self.addTab(vid_detection_widget, "视频检测")
        # self.addTab(about_widget, '联系我')
        self.setTabIcon(0, QIcon("images/UI/03.jpg"))
        self.setTabIcon(1, QIcon("images/UI/03.jpg"))
        # self.setTabIcon(2, QIcon('images/UI/lufei.png'))

    """
    ***上传图片***
    """

    def upload_img(self):
        # 选择录像文件进行读取
        fileName, fileType = QFileDialog.getOpenFileName(self, "Choose file", "", "*.jpg *.png *.tif *.jpeg")
        if fileName:
            suffix = fileName.split(".")[-1]
            save_path = osp.join("images/tmp", "tmp_upload." + suffix)
            shutil.copy(fileName, save_path)
            # 应该调整一下图片的大小，然后统一防在一起
            im0 = cv2.imread(save_path)
            resize_scale = self.output_size / im0.shape[0]
            im0 = cv2.resize(im0, (0, 0), fx=resize_scale, fy=resize_scale)
            cv2.imwrite("images/tmp/upload_show_result.jpg", im0)
            # self.right_img.setPixmap(QPixmap("images/tmp/single_result.jpg"))
            self.img2predict = fileName
            self.left_img.setPixmap(QPixmap("images/tmp/upload_show_result.jpg"))
            # todo 上传图片之后右侧的图片重置，
            self.right_img.setPixmap(QPixmap("images/UI/01.jpg"))

    """
    ***检测图片***
    """

    def detect_img(self):
        model = self.model
        if model is None:
            QMessageBox.warning(self, "权重缺失", "未加载到可用模型权重，请先准备 best.pt 或 yolov5s.pt")
            return
        output_size = self.output_size
        has_announced = False
        source = self.img2predict  # file/dir/URL/glob, 0 for webcam
        imgsz = [640, 640]  # inference size (pixels)
        conf_thres = 0.25  # confidence threshold
        iou_thres = 0.45  # NMS IOU threshold
        max_det = 1000  # maximum detections per image
        device = self.device  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img = False  # show results
        save_txt = False  # save results to *.txt
        save_conf = False  # save confidences in --save-txt labels
        save_crop = False  # save cropped prediction boxes
        nosave = False  # do not save images/videos
        classes = None  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms = False  # class-agnostic NMS
        augment = False  # ugmented inference
        visualize = False  # visualize features
        line_thickness = 3  # bounding box thickness (pixels)
        hide_labels = False  # hide labels
        hide_conf = False  # hide confidences
        half = False  # use FP16 half-precision inference
        dnn = False  # use OpenCV DNN for ONNX inference
        # print(source)
        if source == "":
            QMessageBox.warning(self, "请上传", "请先上传图片再进行检测")
        else:
            source = str(source)
            device = select_device(self.device)
            webcam = False
            stride, names, pt, jit, onnx = model.stride, model.names, model.pt, model.jit, model.onnx
            imgsz = check_img_size(imgsz, s=stride)  # check image size
            save_img = not nosave and not source.endswith(".txt")  # save inference images
            # Dataloader
            if webcam:
                view_img = check_imshow()
                cudnn.benchmark = True  # set True to speed up constant image size inference
                dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt and not jit)
                bs = len(dataset)  # batch_size
            else:
                dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt and not jit)
                bs = 1  # batch_size
            vid_path, vid_writer = [None] * bs, [None] * bs
            # Run inference
            if pt and device.type != "cpu":
                model(torch.zeros(1, 3, *imgsz).to(device).type_as(next(model.model.parameters())))  # warmup
            dt, seen = [0.0, 0.0, 0.0], 0
            for path, im, im0s, vid_cap, s in dataset:
                t1 = time_sync()
                im = torch.from_numpy(im).to(device)
                im = im.half() if half else im.float()  # uint8 to fp16/32
                im /= 255  # 0 - 255 to 0.0 - 1.0
                if len(im.shape) == 3:
                    im = im[None]  # expand for batch dim
                t2 = time_sync()
                dt[0] += t2 - t1
                # Inference
                # visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
                pred = model(im, augment=augment, visualize=visualize)
                t3 = time_sync()
                dt[1] += t3 - t2
                # NMS
                pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
                dt[2] += time_sync() - t3
                # Second-stage classifier (optional)
                # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)
                # Process predictions
                for i, det in enumerate(pred):  # per image
                    seen += 1
                    if webcam:  # batch_size >= 1
                        p, im0, frame = path[i], im0s[i].copy(), dataset.count
                        s += f"{i}: "
                    else:
                        p, im0, frame = path, im0s.copy(), getattr(dataset, "frame", 0)
                    p = Path(p)  # to Path
                    s += "%gx%g " % im.shape[2:]  # print string
                    gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
                    imc = im0.copy() if save_crop else im0  # for save_crop
                    annotator = Annotator(im0, line_width=line_thickness, example=str(names))
                    if len(det):
                        # Rescale boxes from img_size to im0 size
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                        # Print results
                        for c in det[:, -1].unique():
                            n = (det[:, -1] == c).sum()  # detections per class
                            s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                        if not has_announced:
                            best_idx = int(det[:, 4].argmax().item())
                            best_det = det[best_idx]
                            best_cls = int(best_det[5].item())
                            best_conf = float(best_det[4].item())
                            self.speak_detection_result(str(names[best_cls]), best_conf)
                            has_announced = True

                        # Write results
                        for *xyxy, conf, cls in reversed(det):
                            if save_txt:  # Write to file
                                xywh = (
                                    (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                                )  # normalized xywh
                                line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                                # with open(txt_path + '.txt', 'a') as f:
                                #     f.write(('%g ' * len(line)).rstrip() % line + '\n')

                            if save_img or save_crop or view_img:  # Add bbox to image
                                c = int(cls)  # integer class
                                label = None if hide_labels else (names[c] if hide_conf else f"{names[c]} {conf:.2f}")
                                annotator.box_label(xyxy, label, color=colors(c, True))
                                # if save_crop:
                                #     save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg',
                                #                  BGR=True)
                    # Print time (inference-only)
                    LOGGER.info(f"{s}Done. ({t3 - t2:.3f}s)")
                    # Stream results
                    im0 = annotator.result()
                    # if view_img:
                    #     cv2.imshow(str(p), im0)
                    #     cv2.waitKey(1)  # 1 millisecond
                    # Save results (image with detections)
                    resize_scale = output_size / im0.shape[0]
                    im0 = cv2.resize(im0, (0, 0), fx=resize_scale, fy=resize_scale)
                    cv2.imwrite("images/tmp/single_result.jpg", im0)
                    # 目前的情况来看，应该只是ubuntu下会出问题，但是在windows下是完整的，所以继续
                    self.right_img.setPixmap(QPixmap("images/tmp/single_result.jpg"))

            if not has_announced:
                self.speak_detection_result("未识别到手势")

    # 视频检测，逻辑基本一致，有两个功能，分别是检测摄像头的功能和检测视频文件的功能，先做检测摄像头的功能。

    """
    ### 界面关闭事件 ###
    """

    def closeEvent(self, event):
        reply = QMessageBox.question(self, "quit", "Are you sure?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()

    """
    ### 视频关闭事件 ###
    """

    def open_cam(self):
        self.webcam_detection_btn.setEnabled(False)
        self.mp4_detection_btn.setEnabled(False)
        self.vid_stop_btn.setEnabled(True)
        self.vid_source = "0"
        self.webcam = True
        # 把按钮给他重置了
        # print("GOGOGO")
        th = threading.Thread(target=self.detect_vid)
        th.start()

    """
    ### 开启视频文件检测事件 ###
    """

    def open_mp4(self):
        fileName, fileType = QFileDialog.getOpenFileName(self, "Choose file", "", "*.mp4 *.avi")
        if fileName:
            self.webcam_detection_btn.setEnabled(False)
            self.mp4_detection_btn.setEnabled(False)
            # self.vid_stop_btn.setEnabled(True)
            self.vid_source = fileName
            self.webcam = False
            th = threading.Thread(target=self.detect_vid)
            th.start()

    """
    ### 视频开启事件 ###
    """

    # 视频和摄像头的主函数是一样的，不过是传入的source不同罢了
    def detect_vid(self):
        # pass
        model = self.model
        if model is None:
            QMessageBox.warning(self, "权重缺失", "未加载到可用模型权重，请先准备 best.pt 或 yolov5s.pt")
            self.reset_vid()
            return
        output_size = self.output_size
        last_no_target_announce = 0.0
        # source = self.img2predict  # file/dir/URL/glob, 0 for webcam
        imgsz = [640, 640]  # inference size (pixels)
        conf_thres = 0.25  # confidence threshold
        iou_thres = 0.45  # NMS IOU threshold
        max_det = 1000  # maximum detections per image
        # device = self.device  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img = False  # show results
        save_txt = False  # save results to *.txt
        save_conf = False  # save confidences in --save-txt labels
        save_crop = False  # save cropped prediction boxes
        nosave = False  # do not save images/videos
        classes = None  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms = False  # class-agnostic NMS
        augment = False  # ugmented inference
        visualize = False  # visualize features
        line_thickness = 3  # bounding box thickness (pixels)
        hide_labels = False  # hide labels
        hide_conf = False  # hide confidences
        half = False  # use FP16 half-precision inference
        dnn = False  # use OpenCV DNN for ONNX inference
        source = str(self.vid_source)
        webcam = self.webcam
        if webcam:
            self._enqueue_speech("开始摄像头检测")
        else:
            self._enqueue_speech("开始视频检测")
        device = select_device(self.device)
        stride, names, pt, jit, onnx = model.stride, model.names, model.pt, model.jit, model.onnx
        imgsz = check_img_size(imgsz, s=stride)  # check image size
        save_img = not nosave and not source.endswith(".txt")  # save inference images
        # Dataloader
        if webcam:
            view_img = check_imshow()
            cudnn.benchmark = True  # set True to speed up constant image size inference
            dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt and not jit)
            bs = len(dataset)  # batch_size
        else:
            dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt and not jit)
            bs = 1  # batch_size
        vid_path, vid_writer = [None] * bs, [None] * bs
        # Run inference
        if pt and device.type != "cpu":
            model(torch.zeros(1, 3, *imgsz).to(device).type_as(next(model.model.parameters())))  # warmup
        dt, seen = [0.0, 0.0, 0.0], 0
        for path, im, im0s, vid_cap, s in dataset:
            t1 = time_sync()
            im = torch.from_numpy(im).to(device)
            im = im.half() if half else im.float()  # uint8 to fp16/32
            im /= 255  # 0 - 255 to 0.0 - 1.0
            if len(im.shape) == 3:
                im = im[None]  # expand for batch dim
            t2 = time_sync()
            dt[0] += t2 - t1
            # Inference
            # visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            pred = model(im, augment=augment, visualize=visualize)
            t3 = time_sync()
            dt[1] += t3 - t2
            # NMS
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
            dt[2] += time_sync() - t3
            # Second-stage classifier (optional)
            # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)
            # Process predictions
            for i, det in enumerate(pred):  # per image
                seen += 1
                if webcam:  # batch_size >= 1
                    p, im0, frame = path[i], im0s[i].copy(), dataset.count
                    s += f"{i}: "
                else:
                    p, im0, frame = path, im0s.copy(), getattr(dataset, "frame", 0)
                p = Path(p)  # to Path
                # save_path = str(save_dir / p.name)  # im.jpg
                # txt_path = str(save_dir / 'labels' / p.stem) + (
                #     '' if dataset.mode == 'image' else f'_{frame}')  # im.txt
                s += "%gx%g " % im.shape[2:]  # print string
                gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
                imc = im0.copy() if save_crop else im0  # for save_crop
                annotator = Annotator(im0, line_width=line_thickness, example=str(names))
                if len(det):
                    # Rescale boxes from img_size to im0 size
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                    # Print results
                    for c in det[:, -1].unique():
                        n = (det[:, -1] == c).sum()  # detections per class
                        s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                    best_idx = int(det[:, 4].argmax().item())
                    best_det = det[best_idx]
                    best_cls = int(best_det[5].item())
                    best_conf = float(best_det[4].item())
                    self.speak_detection_result(str(names[best_cls]), best_conf)
                    last_no_target_announce = pytime.time()
                else:
                    now = pytime.time()
                    if now - last_no_target_announce >= 3.0:
                        self.speak_detection_result("未识别到手势")
                        last_no_target_announce = now

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                        # with open(txt_path + '.txt', 'a') as f:
                        #     f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img or save_crop or view_img:  # Add bbox to image
                        c = int(cls)  # integer class
                        label = None if hide_labels else (names[c] if hide_conf else f"{names[c]} {conf:.2f}")
                        annotator.box_label(xyxy, label, color=colors(c, True))
                        # if save_crop:
                        #     save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg',
                        #                  BGR=True)
                # Print time (inference-only)
                LOGGER.info(f"{s}Done. ({t3 - t2:.3f}s)")
                # Stream results
                # Save results (image with detections)
                im0 = annotator.result()
                frame = im0
                resize_scale = output_size / frame.shape[0]
                frame_resized = cv2.resize(frame, (0, 0), fx=resize_scale, fy=resize_scale)
                cv2.imwrite("images/tmp/single_result_vid.jpg", frame_resized)
                self.vid_img.setPixmap(QPixmap("images/tmp/single_result_vid.jpg"))
                # self.vid_img
                # if view_img:
                # cv2.imshow(str(p), im0)
                # self.vid_img.setPixmap(QPixmap("images/tmp/single_result_vid.jpg"))
                # cv2.waitKey(1)  # 1 millisecond
            if cv2.waitKey(25) & self.stopEvent.is_set() == True:
                self.stopEvent.clear()
                self.webcam_detection_btn.setEnabled(True)
                self.mp4_detection_btn.setEnabled(True)
                self.reset_vid()
                break
        # self.reset_vid()

    """
    ### 界面重置事件 ###
    """

    def reset_vid(self):
        self.webcam_detection_btn.setEnabled(True)
        self.mp4_detection_btn.setEnabled(True)
        self.vid_img.setPixmap(QPixmap("images/UI/02.jpg"))
        self.vid_source = "0"
        self.webcam = True

    """
    ### 视频重置事件 ###
    """

    def close_vid(self):
        self.stopEvent.set()
        self.reset_vid()


if __name__ == "__main__":
    try:
        ensure_python_314()
    except RuntimeError as e:
        print(f"❌ {e}")
        sys.exit(1)

    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())
