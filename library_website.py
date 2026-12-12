import edge_tts
from fastapi import Body
import os
import uvicorn
import sys
import json
import asyncio
from pathlib import Path
from fastapi import FastAPI, Request
from openai import AsyncOpenAI
from pydantic import BaseModel
from fastapi.responses import FileResponse, StreamingResponse
from _common import has_key, load_env, model_name

from agent_tools import TOOLS, REGISTRY


app = FastAPI(title="对话流演示")
# 定义请求模型
class TTSRequest(BaseModel):
    text: str
    voice: str = "zh-CN-XiaoxiaoNeural"
    rate: str = "+0%"

@app.post("/api/tts")
async def generate_tts(body: TTSRequest):
    try:
        # 使用 edge-tts 生成音频
        communicate = edge_tts.Communicate(body.text, body.voice, rate=body.rate)
        
        async def audio_stream():
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    yield chunk["data"]
        
        return StreamingResponse(audio_stream(), media_type="audio/mpeg")
    except Exception as e:
        print(f"TTS 报错: {e}") # 加一句打印方便排查
        return {"error": str(e)}
    
load_env()
PAGE = Path(__file__).resolve().parent / "chat_page.html"


SYSTEM = (
    "你是GUO的智能助手即管家，会尽量满足我的要求，有理有据的回答我的问题并附上答案的来源。"
    "如果用户问及具体的'库存数量'、'订单状态'、'发送提醒'等业务数据时，"
    "请务必调用你绑定的工具来获取真实数据，绝不要凭空捏造。"
)

class ChatIN(BaseModel):
    question: str
    history: list[dict] = []

def make_client():
    return AsyncOpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        timeout=60.0
    )

async def mock_stream(question: str):
    text = f"演示模式：你问的是 {question}\n这一行还是逐字输出"
    for ch in text:
        await asyncio.sleep(0.02)
        yield ch

@app.get("/health")
async def health(): return {"status": "ok"}

@app.get("/")
async def index(): return FileResponse(PAGE, media_type="text/html")

@app.post("/api/chat")
async def chat(body: ChatIN, request: Request):
    messages = [{"role": "system", "content": SYSTEM}]
    messages += body.history[-8:]
    messages.append({"role": "user", "content": body.question})
    
    async def gen():
        if not has_key():
            async for piece in mock_stream(body.question):
                if await request.is_disconnected(): break
                yield f"data:{json.dumps({'d': piece}, ensure_ascii=False)}\n\n"
            yield "data:[DONE]\n\n"
            return

        client = make_client()
        
        # 👇 核心修改：用 max_steps 循环，支持大模型多步调用工具
        max_steps = 5
        
        for step in range(max_steps):
            if await request.is_disconnected(): break
            
            try:
                # 每一轮都带上 tools，因为大模型可能看完结果后决定继续用工具
                stream = await client.chat.completions.create(
                    model=model_name(),
                    messages=messages,
                    tools=TOOLS,  # 👈 挂载工具说明书
                    temperature=0.3,
                    max_tokens=600,
                    stream=True
                )
                
                tool_calls_data = []
                current_tool_call = None
                current_content = ""
                
                async for chunk in stream:
                    if await request.is_disconnected(): break
                    delta = chunk.choices[0].delta
                    
                    # 1. 普通文本流式输出
                    if delta.content:
                        current_content += delta.content
                        yield f"data:{json.dumps({'d': delta.content}, ensure_ascii=False)}\n\n"
                    
                    # 2. 收集工具调用请求
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            if tc.index is not None:
                                if len(tool_calls_data) <= tc.index:
                                    tool_calls_data.append({
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {"name": tc.function.name, "arguments": ""}
                                    })
                                    current_tool_call = tool_calls_data[tc.index]
                                if tc.function.arguments:
                                    current_tool_call["function"]["arguments"] += tc.function.arguments

                # 3. 如果没有工具调用，说明这轮对话彻底结束，直接退出循环
                if not tool_calls_data:
                    break
                
                # 4. 通知前端正在调工具
                yield f"data:{json.dumps({'tool_call': True}, ensure_ascii=False)}\n\n"
                
                # 把大模型的决定加入历史
                messages.append({
                    "role": "assistant",
                    "content": current_content or None,
                    "tool_calls": tool_calls_data
                })
                
                # 5. 执行具体的工具逻辑（这里完美复原了你之前 run 里的防御逻辑）
                for tc in tool_calls_data:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"] or "{}"
                    
                    lowered = raw_args.lower()
                    # 危险指令拦截
                    if any(k in lowered for k in ("drop", "delete", "truncate", "update")):
                        result = {"error": "参数包含危险语句，已拒绝执行"}
                    else:
                        # 👇 去 REGISTRY 找真实函数
                        fn = REGISTRY.get(fn_name)
                        if fn is None:
                            result = {"error": f"未知工具 {fn_name}"}
                        else:
                            try:
                                args = json.loads(raw_args)
                                # 👇 核心：把参数传给真实函数！
                                result = fn(**args) 
                            except Exception as e:
                                result = {"error": f"参数不合法：{type(e).__name__}: {e}"}
                    
                    # 把工具执行结果塞回历史
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, ensure_ascii=False)
                    })
                
                # 循环继续，回到 for step 的开头，把工具结果发给大模型
                
            except Exception as e:
                yield f"data:{json.dumps({'d': f'\n(后端报错: {str(e)})'}, ensure_ascii=False)}\n\n"
                break
                
        yield "data:[DONE]\n\n"
        
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

def run_server() -> None:
    print("页面地址:http://127.0.0.1:8000/")
    uvicorn.run("library_website:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), reload=True)

if __name__ == "__main__":
    run_server()