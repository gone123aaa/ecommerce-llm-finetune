# 推理入口，模型加载和会话管理见 ecommerce_v3.py。普通 LoRA 使用 output_v3。
from ecommerce_v3 import chat


if __name__ == "__main__":
    chat(nf4=False)
