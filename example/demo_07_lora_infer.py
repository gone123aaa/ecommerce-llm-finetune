# ================= 导入依赖 =================
import torch  # PyTorch，用于模型推理

# 手足口病有什么治疗方法？
# 手足口病有什么治疗方法？
# HuggingFace模型和分词器
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel  # LoRA加载工具（PEFT库）

# ================= 0. 路径配置 =================
# 👉 原始大模型路径（base model）
MODEL_PATH = "./model/Qwen/Qwen2.5-1.5B-Instruct"
# 👉 你训练好的LoRA权重路径
ADAPTER_PATH = "./output_qwen2.5_lora/checkpoint-12500"
# ================= 1. tokenizer =================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, trust_remote_code=True  # 👉 允许加载Qwen自定义代码
)
# ================= 2. 加载基础模型 =================
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",  # 👉 自动分配到GPU（推荐）
    trust_remote_code=True,
    torch_dtype=torch.float16,  # 👉 半精度，省显存
)

# ================= 3. 加载LoRA =================
# 是将两个模型合并到一起推理使用
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
# model = model.merge_and_unload()
# 👉 把LoRA权重“合并进”原模型（推理更快）
# 👉 合并后就不再依赖LoRA结构
# 要注意： 合并之后  原始模型的权重永久改变 不可逆
model.eval()  # 👉 切换到推理模式（关闭dropout等）
print("🤖 模型已加载，开始对话！（输入 exit 退出）\n")
# ================= 4. system prompt（非常关键） =================
SYSTEM_PROMPT = (
    "你是一名专业医生，只回答用户问题本身，回答要简洁、完整，必须自然结束，不能说一半。"
)
# 👉 给模型一个“人设”和回答风格约束
# ================= 5. 多轮对话 =================
history = SYSTEM_PROMPT + "\n"
# 👉 用字符串维护上下文（简单但有效）

while True:
    user_input = input("👤 用户：")

    # 👉 退出条件
    if user_input.strip().lower() in ["exit", "quit"]:
        print("👋 已退出对话")
        break

    # ===== 构造输入 =====
    prompt = history + f"问：{user_input}\n答："
    # 👉 构造对话格式（关键！）
    # 👉 模型看到的是：
    # 问：xxx
    # 答：

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    # 👉 转成token，并送入GPU

    # ===== 模型生成 =====
    with torch.no_grad():  # 👉 关闭梯度，节省显存
        outputs = model.generate(
            **inputs,
            max_new_tokens=180,  # 👉 最多生成180个token（防截断）
            do_sample=True,  # 👉 开启采样（更自然）
            temperature=0.6,  # 👉 随机性（越低越保守）
            top_p=0.85,  # 👉 nucleus sampling
            repetition_penalty=1.15,  # 👉 防止重复
            eos_token_id=tokenizer.eos_token_id,  # 👉 结束token
            pad_token_id=tokenizer.eos_token_id,  # 👉 padding用eos
        )

    # ===== ✅ 只取“新生成”的内容 =====
    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    ).strip()

    # 👉 解释：
    # outputs[0] = 输入 + 模型生成
    # inputs["input_ids"].shape[-1] = 输入长度
    # 👉 所以这里是在“截掉输入”，只保留生成部分

    # ===== ✅ 清理异常内容 =====
    stop_words = ["问：", "Human:", "Assistant:", "🤖"]
    for w in stop_words:
        if w in answer:
            answer = answer.split(w)[0].strip()
            # 👉 防止模型乱生成下一轮对话标记

    # ===== ✅ 强制句子结束 =====
    if not answer.endswith(("。", ".", "！", "!")):
        answer += "。"
        # 👉 防止回答突然截断（很实用的小技巧）

    print(f"🤖 助手：{answer}\n")

    # ===== 更新历史 =====
    history += f"问：{user_input}\n答：{answer}\n"
    # 👉 把本轮对话加入上下文

    # ===== ✅ 控制上下文长度（防爆显存）=====
    max_history_tokens = 600

    input_ids = tokenizer(history)["input_ids"]
    # 👉 重新编码整个history

    if len(input_ids) > max_history_tokens:
        input_ids = input_ids[-max_history_tokens:]
        # 👉 只保留最后1500个token

        history = tokenizer.decode(input_ids, skip_special_tokens=True)
        # 👉 再转回文本，继续对话
