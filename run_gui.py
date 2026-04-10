#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
启动 PyQt5 GUI 应用的脚本
"""

import sys
from pathlib import Path

# 添加项目根目录与 vendor/yolov5 到 Python 路径
ROOT = Path(__file__).parent.resolve()
YOLOV5_ROOT = ROOT / "vendor" / "yolov5"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(YOLOV5_ROOT) not in sys.path:
    sys.path.insert(0, str(YOLOV5_ROOT))

REQUIRED_PYTHON = (3, 14)


def check_python_version():
    """检查 Python 运行时版本是否为 3.14"""
    current_version = sys.version_info[:2]
    if current_version != REQUIRED_PYTHON:
        required = ".".join(map(str, REQUIRED_PYTHON))
        current = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        print("❌ Python 版本不符合要求:")
        print(f"  - 当前版本: {current}")
        print(f"  - 要求版本: {required}.x")
        print("\n请切换到 Python 3.14 后重新运行:")
        print("  uv python install 3.14")
        print("  uv sync --python 3.14")
        print("  uv run python run_gui.py")
        sys.exit(1)

    print(f"✅ Python 版本检查通过: {sys.version_info.major}.{sys.version_info.minor}")


def check_dependencies():
    """检查必需的依赖是否安装"""
    # Windows 下先导入 torch, 再导入 PyQt5, 可规避部分 DLL 初始化冲突
    required_modules = {
        "torch": "torch",
        "PyQt5": "PyQt5",
        "cv2": "opencv-python",
        "numpy": "numpy",
    }

    missing = []
    for module_name, package_name in required_modules.items():
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        print("❌ 缺少必需的依赖:")
        for package in missing:
            print(f"  - {package}")
        print("\n请运行以下命令安装依赖:")
        print("  uv sync")
        sys.exit(1)

    print("✅ 所有依赖已安装")


def create_required_directories():
    """创建必需的目录"""
    required_dirs = [
        "images/tmp",
        "runs/train/exps/weights",
    ]

    for dir_path in required_dirs:
        full_path = ROOT / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ 目录已就绪: {dir_path}")


def main():
    """主函数"""
    print("=" * 50)
    print("YOLOv5 手势检测系统 - GUI 启动")
    print("=" * 50)
    print()

    # 检查 Python 版本
    print("检查 Python 版本...")
    check_python_version()
    print()

    # 检查依赖
    print("检查依赖...")
    check_dependencies()
    print()

    # 创建必需的目录
    print("准备工作目录...")
    create_required_directories()
    print()

    # 启动 GUI
    print("启动 GUI 应用...")
    print("-" * 50)
    print()

    try:
        from PyQt5.QtWidgets import QApplication

        from window import MainWindow

        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
