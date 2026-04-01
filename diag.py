import sys
import os

print("--- 诊断开始 ---")
print(f"Python 路径：{sys.executable}")
print(f"当前目录：{os.getcwd()}")

try:
    import torch
    print("1. torch 导入成功。")
except Exception as e:
    print(f"1. torch 导入失败：{e}")
    sys.exit()

try:
    import torchvision
    print("2. torchvision 导入成功。")
except Exception as e:
    print(f"2. torchvision 导入失败：{e}")
    sys.exit()
    
try:
    import matplotlib.pyplot as plt
    print("3. matplotlib 导入成功。")
except Exception as e:
    print(f"3. matplotlib 导入失败：{e}")
    sys.exit()

try:
    from config import Config
    print("4. config 导入成功。")
except Exception as e:
    print(f"4. config 导入失败：{e}")
    sys.exit()

try:
    from models.transceiver import ViT_JSCC_System
    print("5. transceiver 导入成功。")
except Exception as e:
    print(f"5. transceiver 导入失败：{e}")
    sys.exit()

print("--- 所有核心组件导入成功 ---")