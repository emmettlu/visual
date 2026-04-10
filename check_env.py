#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境检查脚本

检查项目运行所需的所有依赖和环境配置是否正确。
"""

import platform
import sys
from pathlib import Path


def check_python_version():
    """检查 Python 版本"""
    print("=" * 60)
    print("🔍 检查 Python 版本...")
    print("=" * 60)

    version_info = sys.version_info
    version_str = f"{version_info.major}.{version_info.minor}.{version_info.micro}"
    print(f"✓ Python 版本: {version_str}")
    print(f"✓ 平台: {platform.platform()}")

    if version_info.major < 3 or (version_info.major == 3 and version_info.minor < 8):
        print("✗ 错误: 需要 Python 3.8 或更高版本")
        return False

    print("✓ Python 版本检查通过\n")
    return True


def check_package(package_name, import_name=None):
    """检查单个包是否已安装"""
    if import_name is None:
        import_name = package_name

    try:
        module = __import__(import_name)
        version = getattr(module, "__version__", "unknown")
        print(f"✓ {package_name:<20} {version}")
        return True
    except ImportError:
        print(f"✗ {package_name:<20} 未安装")
        return False


def check_dependencies():
    """检查所有依赖包"""
    print("=" * 60)
    print("🔍 检查依赖包...")
    print("=" * 60)

    required_packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("numpy", "numpy"),
        ("opencv-python", "cv2"),
        ("PyQt5", "PyQt5"),
        ("PyYAML", "yaml"),
        ("Pillow", "PIL"),
        ("tqdm", "tqdm"),
        ("requests", "requests"),
    ]

    results = {}
    for package_name, import_name in required_packages:
        results[package_name] = check_package(package_name, import_name)

    print()
    return all(results.values())


def check_torch():
    """检查 PyTorch 配置"""
    print("=" * 60)
    print("🔍 检查 PyTorch...")
    print("=" * 60)

    try:
        import torch

        print(f"✓ PyTorch 版本: {torch.__version__}")
        print(f"✓ CUDA 可用: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"✓ CUDA 版本: {torch.version.cuda}")
            print(f"✓ cuDNN 版本: {torch.backends.cudnn.version()}")
            print(f"✓ GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("⚠ CUDA 不可用，将使用 CPU")

        print("✓ PyTorch 检查通过\n")
        return True
    except Exception as e:
        print(f"✗ PyTorch 检查失败: {e}\n")
        return False


def check_opencv():
    """检查 OpenCV"""
    print("=" * 60)
    print("🔍 检查 OpenCV...")
    print("=" * 60)

    try:
        import cv2

        print(f"✓ OpenCV 版本: {cv2.__version__}")
        print(f"✓ CUDA 支持: {cv2.cuda.getCudaEnabledDeviceCount() > 0}")
        print("✓ OpenCV 检查通过\n")
        return True
    except Exception as e:
        print(f"✗ OpenCV 检查失败: {e}\n")
        return False


def check_pyqt():
    """检查 PyQt5"""
    print("=" * 60)
    print("🔍 检查 PyQt5...")
    print("=" * 60)

    try:
        from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        from PyQt5.QtWidgets import QApplication

        print(f"✓ PyQt5 版本: {PYQT_VERSION_STR}")
        print(f"✓ Qt 版本: {QT_VERSION_STR}")
        print("✓ PyQt5 检查通过\n")
        return True
    except Exception as e:
        print(f"✗ PyQt5 检查失败: {e}\n")
        return False


def check_project_structure():
    """检查项目结构"""
    print("=" * 60)
    print("🔍 检查项目结构...")
    print("=" * 60)

    current_dir = Path.cwd()
    required_files = [
        "train.py",
        "window.py",
        "pyproject.toml",
    ]

    optional_dirs = [
        "models",
        "utils",
        "data",
        "runs",
    ]

    all_ok = True
    for file_name in required_files:
        file_path = current_dir / file_name
        if file_path.exists():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name} 缺失")
            all_ok = False

    print()
    for dir_name in optional_dirs:
        dir_path = current_dir / dir_name
        if dir_path.exists():
            print(f"✓ {dir_name}/ 目录存在")
        else:
            print(f"⚠ {dir_name}/ 目录缺失（可能需要）")

    print()
    return all_ok


def main():
    """主函数"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "YOLOv5 手势检测系统 - 环境检查".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")
    print()

    checks = [
        ("Python 版本", check_python_version),
        ("项目结构", check_project_structure),
        ("依赖包", check_dependencies),
        ("PyTorch", check_torch),
        ("OpenCV", check_opencv),
        ("PyQt5", check_pyqt),
    ]

    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"✗ {name} 检查出错: {e}\n")
            results[name] = False

    # 打印总结
    print("=" * 60)
    print("📋 检查总结")
    print("=" * 60)
    for name, result in results.items():
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name:<20} {status}")

    print()

    all_passed = all(results.values())
    if all_passed:
        print("🎉 环境检查全部通过！可以运行应用了。")
        print()
        print("运行方式:")
        print("  - GUI 应用:  python window.py")
        print("  - 训练模型:  python train.py --help")
        return 0
    else:
        print("⚠️  环境检查未全部通过，请修复上述错误。")
        print()
        print("常见解决方案:")
        print("  1. 运行: uv sync")
        print("  2. 激活虚拟环境")
        print("  3. 重新运行此脚本检查")
        return 1


if __name__ == "__main__":
    sys.exit(main())
