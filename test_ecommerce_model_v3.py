import argparse
from pathlib import Path
import torch
from ecommerce_v3 import adapter, history, load, output, reply, tokenizer
from prepare_ecommerce_v3 import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["base", "lora", "both"], default="lora")
    parser.add_argument("--nf4", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tok = tokenizer()
    folder = Path(output(args.nf4))
    paths = {"base": None, "lora": adapter(args.nf4)}
    targets = {"both": ["base", "lora"]}
    cases = read("data/ecommerce_test_18.json")
    # 依次加载各组权重，报告按模型分开保存，便于按题号对照。
    for name in targets.get(args.model, [args.model]):
        model = load(args.nf4, paths[name])
        lines = [f"# 客服评估 {name}"]
        for case in cases:
            question = case["context"] + "\n用户问题：" + case["user_question"]
            # 每题使用新历史。参考回答和考察点只写入报告，避免泄露给模型。
            answer = reply(model, tok, history(), question, args.max_new_tokens)
            lines.extend(["## " + case["test_id"] + " " + case["subcategory"],
                          question, "模型回答：" + answer,
                          "参考回答：" + case["reference_answer"],
                          "考察点：" + "、".join(case["evaluation_points"])])
        folder.mkdir(exist_ok=True)
        path = folder / f"test_results_{name}.md"
        path.write_text("\n\n".join(lines), encoding="utf-8")
        print(path)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
