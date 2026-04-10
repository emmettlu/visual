#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
启动 PyQt5 GUI 应用的脚本
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_dependencies():
    """检查必需的依赖是否安装"""
    required_modules = {
        "PyQt5": "PyQt5",
        "cv2": "opencv-python",
        "torch": "torch",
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
        print(f"  uv sync")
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
