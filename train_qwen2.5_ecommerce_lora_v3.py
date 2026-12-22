# 训练入口，样本编码和损失计算见 train_ecommerce_v3.py。普通 LoRA 使用 output_v3。
from train_ecommerce_v3 import train


if __name__ == "__main__":
    train(nf4=False)
