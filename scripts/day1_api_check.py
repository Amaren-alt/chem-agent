"""Day 1 验证 2：确认 DeepSeek API 调通。"""

import os
from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

    if not api_key or api_key.startswith("sk-xxxx"):
        raise SystemExit(
            "未检测到有效的 DEEPSEEK_API_KEY。\n"
            "请先在 chem-agent 目录下新建 .env 文件（可参考 .env.example），填入你的 Key 再运行。"
        )

    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个简洁的化学助手。"},
            {"role": "user", "content": "用一句话说明乙醇的分子式和常见用途。"},
        ],
    )
    print("DeepSeek 回复：")
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
