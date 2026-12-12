import os 
import time
from pathlib import Path
from typing import Iterator

Root = Path(__file__).resolve().parent

def section(title:str) -> None:
    print("\n"+"="*30)
    print(f"{title}")
    print("="*50)
'''====================================================================
                    section()打印表头
===================================================================='''
def load_env() ->None:
    path = Root / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key,value = line.split("=",1)
        os.environ.setdefault(key.strip(),value.strip().strip("'").strip('"'))

def has_key() -> bool:
    load_env()
    return bool(os.getenv("LLM_API_KEY"))
#===has_key()=======================
'''====================================================================
                    has_key() 获取密钥
===================================================================='''

def _mock_text(message:list[dict])->str:
    question = ""
    for msg in reversed(message):
        if msg.get("role") == "user":
            question = str(msg.get("content",""))
            break
    return (
        f"(演示模式:未读取到 LLM_API_KEY)\n"
        f"你问的是{question}"
    )
#===_mock_text()====================

def model_name()->str:
    load_env()
    return os.getenv("LLM_MODEL","deepseek-flash")

#===model_name()====================

def _client():
    from openai import OpenAI
    load_env()
    return OpenAI(
        opi_key = os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL","https://api.deepseek.com"),
        timeout = 60.0
    )
#===_client()========================
def ask(message:list[dict],**kwargs) ->str:
    if not has_key():
        return _mock_text(message)
    params = {
        "modle":model_name(),
        "message":message,
        "temperature":kwargs.pop("temperature",0.3),
        "max_tokens":kwargs.pop("max_tokens",600)
    }
    params.update(kwargs)
    resp = _client().chat.completions.create(**params)
    return resp.choices[0].message.content or ""
'''====================================================================
                    ask()返回大模型非流式输出
===================================================================='''


def raw(messages:list[dict],**kwargs):
    if not has_key():
        return None
    params = {
        "model":model_name(),
        "messages":messages,
        "temperature":kwargs.pop("temperature",0.3),
        "max_tokens":kwargs.pop("max_tokens",600)
    }
    params.update(kwargs)
    return _client().chat.completions.create(**params)

'''====================================================================
                             raw()
===================================================================='''

def ask_stream(messages: list[dict], **kwargs) -> Iterator[str]:
    if not has_key():
        for ch in _mock_text(messages):
            time.sleep(0.012)
            yield ch
        return

    params = {
        "model": model_name(),
        "messages": messages,
        "temperature": kwargs.pop("temperature", 0.3),
        "max_tokens": kwargs.pop("max_tokens", 600),
        "stream": True,
    }
    params.update(kwargs)
    stream = _client().chat.completions.create(**params)
    for chunk in stream:
        piece = chunk.choices[0].delta.content or ""
        if piece:
            yield piece
'''====================================================================
                    ask_stream()返回大模型流式输出
===================================================================='''

def require_key(scene: str) -> None:
    if has_key():
        return
    print(f"【需要 API Key】{scene}")
    print("步骤：")
    print("  1. 在本目录执行 cp .env.example .env")
    print("  2. 打开 .env 填入 LLM_API_KEY（DeepSeek / 通义 / 智谱均可）")
    print("  3. 重新运行本脚本")
    raise SystemExit(1)
