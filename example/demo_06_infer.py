import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ================= 基础配置 =================
# 基座模型的路径
MODEL_PATH = "./model/Qwen/Qwen2.5-1.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")

# ================= tokenizer =================
# 创建一个分词器实例 主要是 将词 转换成 token_id（输入的时候）  同时可以将 token_id 转换成 词（生成内容的时候）
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
# ================= 模型 =================
# 创建模型实例
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,  # 模型的路径
    trust_remote_code=True,
    torch_dtype=(
        torch.float16 if device == "cuda" else torch.float32
    ),  # cpu 对半精度支持不友好
).to(device)

model.eval()  # 开启推理模式
print("🤖 模型加载完成，开始对话！（输入 exit 退出）\n")
# ================= 对话历史（结构化） =================

messages = [
    # 可选：系统提示（推荐）
    {"role": "system", "content": "你是一个专业、严谨的AI助手。"}
]

# ================= 多轮对话 =================
while True:
    user_input = input("👤 用户：")

    if user_input.strip().lower() in ["exit", "quit"]:
        print("👋 已退出对话")
        break

    # 1️⃣ 添加用户输入
    messages.append({"role": "user", "content": user_input})

    # 2️⃣ 构造模型输入（关键！）
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device)

    # print("inputs：", inputs)

    # 3️⃣ 生成
    with torch.no_grad():  # 不进行梯度计算   不更新参数
        outputs = model.generate(
            inputs,
            max_new_tokens=256,
            do_sample=True,  # 随机采样
            temperature=0.7,  # 温度 控制多样性  temperature越大则越发散
            top_p=0.9,  #  累计改的阈值
            repetition_penalty=1.1,  # 惩罚重复
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 4️⃣ 只取新生成内容（重点！）
    #  将生成的token转换成文字
    response = tokenizer.decode(
        outputs[0][inputs.shape[-1] :], skip_special_tokens=True
    ).strip()

    # 5️⃣ 输出
    print(f"🤖 助手：{response}\n")

    # 6️⃣ 写入历史
    messages.append({"role": "assistant", "content": response})

    # 7️⃣ 控制上下文长度（防止爆显存）
    if len(messages) > 20:
        # 保留 system + 最近对话
        messages = [messages[0]] + messages[-18:]
