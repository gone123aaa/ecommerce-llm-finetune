# 训练入口，样本编码和损失计算见 train_ecommerce_v3.py。NF4 适配器保存在 output_qlora_v3。
from train_ecommerce_v3 import train


if __name__ == "__main__":
    train(nf4=True)
