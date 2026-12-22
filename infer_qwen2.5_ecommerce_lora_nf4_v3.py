# 推理入口，模型加载和会话管理见 ecommerce_v3.py。NF4 适配器保存在 output_qlora_v3。
from ecommerce_v3 import chat


if __name__ == "__main__":
    chat(nf4=True)
