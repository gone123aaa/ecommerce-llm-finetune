import os
import torch

# 在魔搭社区下载
from modelscope.hub.snapshot_download import snapshot_download

from transformers import AutoTokenizer, AutoModelForCausalLM

# 模型名称 也是在平台上的名称
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
# 下载示例优先检查此路径。实际下载目录需要与 ecommerce_v1.py 中的 MODEL 核对。
LOCAL_MODEL_PATH = "./model/Qwen/Qwen/Qwen2.5-3B-Instruct"  # 你的本地路径



CACHE_DIR = "./model"  # 下载缓存目录

# ==========================================
# 设备选择（自动GPU）
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"当前设备: {device}")
# ==========================================
# 模型路径选择（优先本地）
# ==========================================
if os.path.exists(LOCAL_MODEL_PATH):
    print("✅ 使用本地模型")
    model_dir = LOCAL_MODEL_PATH
else:
    print("⬇️ 本地不存在，开始下载模型...")
    model_dir = snapshot_download(MODEL_NAME, cache_dir=CACHE_DIR)

print(f"模型路径: {model_dir}")

# ==========================================
# 加载模型
# ==========================================
print("正在加载模型...")
# 加载分词实例
# tokenizer实例：任务与 分词+ 编码+解码 有关
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 加载模型实例
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    trust_remote_code=True,
    # cpu对半精度支持不友好
    torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
).to(device)

# 开启推理模式
model.eval()

print("✅ 模型加载完成！")
print("=" * 40)

# ==========================================
# 基座试用仅保留用户输入，完整多轮对话请使用 V1 推理脚本。
# ==========================================
messages = []
try:
    while True:
        query = input("👤 用户: ")
        if query.lower() in ["exit", "quit", "退出"]:
            print("👋 再见！")
            break
        if not query.strip():
            continue

        # 加入用户消息 用户输入
        messages.append({"role": "user", "content": query})
        # 构造输入 要将message 转换成 现在模型需要的模板形式
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # 将聊天模板生成的文本编码成模型所需的张量。
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():  # 不进行梯度计算
            outputs = model.generate(
                **inputs,  # 字典解包
                max_new_tokens=256,  # 最多新增 256 个 token，不计输入长度
                do_sample=True,  # 基座演示使用随机采样，V1 评测使用贪心解码。
                temperature=0.7,  # 控制的模型生成内容的 发散程度
                top_p=0.9,
                repetition_penalty=1.1,  # 惩罚  重复的词
            )
        # 输出以输入序列开头，按实际输入长度切出新增的回复。
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :])

        print(f"🤖 模型: {response}")
        print("-" * 40)

except Exception as e:
    print(f"❌ 发生错误: {e}")
