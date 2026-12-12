import  json
import os
import sys
from openai import OpenAI
from dataclasses import dataclass,field
from datetime import date
from _common import has_key,load_env,model_name,section

load_env()



@dataclass
class _Function:
    name:str
    arguments:str
#-----------------------------------_Function
@dataclass
class _ToolCall:
    id:str
    function: _Function
    type :str = "function"
#-------------------------------------_ToolCall
@dataclass
class _Message:
    content:str | None = None
    tool_calls : list[_ToolCall] = field(default_factory=list)

#----------------------------------------_Message

def _brief(msg:dict)->str:
    raw = str(msg.get("content",""))
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:40]
    if "error" in data:
        return f"查询失败：{data["error"]}"
    if "order_id" in data:
        return f"订单 {data["order_id"]}状态：{data.get("status")}"
    if data.get("status") == "need_confirm":
        return f"待确认：{data.get("preview")}"
    if "qty" in data:
        return f"{data.get("sku")} 当前库存 {data["qty"]}"
    return raw[:40]

#--------------------------------------------_brief()

def fake_model(messages:list[dict],call_index:int)->_Message:
    user_text = ""
    for m in messages:
        if m.get("role") == "user":
            user_text = str(m.get("content",""))
    already = [m for m in messages if m.get("role")=="tool"]
    if call_index==0:
        if "删" in user_text or "drop" in user_text.lower():
            return _Message(content = "这个操作会删除全部数据，我不能执行")
        if "库存" in user_text or "够不够" in user_text:
            return _Message(tool_calls=[
                _ToolCall("call_1",_Function("get_stock",'{"sku":"SKU-1002"}'))
            ])
        if "订单" in user_text:
            return _Message(tool_calls=[
                _ToolCall("call_1",_Function("query_order",'{"order_id":"2024112801"}'))
            ])
        return _Message(content="请提供你的订单号或商品编码")
    if call_index == 1 and "库存" in user_text and "发邮件" in user_text:
        return _Message(tool_calls=[
            _ToolCall("call_2",_Function(
                "send_alert",
                json.dumps({"sku":"SKU-1002","message":"SKU-1002 库存8，低于安全值 20",
                            "confirm":False},ensure_ascii=False)
            ))
        ])
    summary = ";".join(_brief(m) for m in already) or "(无工具结果)"
    return _Message(content=f"根据查询结果:{summary}")
#==================================fake_model()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": (
                "查询指定 SKU 的当前库存数量。"
                "用户问「还有多少」「够不够」「库存」时调用本工具。"
                "只问订单状态时不要用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "商品编码，形如 SKU-1001"},
                },
                "required": ["sku"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": (
                "按订单号查询订单详情（状态、数量）。"
                "用户给出订单号时调用；用户只说「我的订单」而没有单号时，先反问。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号，形如 20241128001"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_alert",
            "description": (
                "向采购部门发送补货提醒邮件。这是写操作，会产生真实副作用。"
                "只有在库存低于安全值、且用户明确要求通知采购时才调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "商品编码"},
                    "message": {"type": "string", "description": "提醒正文"},
                    "confirm": {
                        "type": "boolean",
                        "description": "用户是否已明确确认发送。未确认时传 false，只返回预览。",
                        "default": False,
                    },
                },
                "required": ["sku", "message"],
            },
        },
    },
]

#--------------------------------------TOOLS

def run(question:str,max_steps:int=6)->str:
    messages = [
        {"role":"system","content":"你是库存订单助手，需要数据时必须要调用工具，不要凭空回答"},
        {"role":"user","content":question}
    ]
    client = None
    if has_key():
        client = OpenAI(api_key=os.environ["LLM_API_KEY"],
                        base_url=os.getenv("LLM_BASE_URL","https://api.deepseek.com"),
                        timeout=60.0)
    for step in range(max_steps):
        if client:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=TOOLS,
                temperature=0
            )
            msg = resp.choices[0].message
            print(f"[step {step+1}]模型给出{msg}")
            tool_calls = msg.tool_calls or []
        else:
            msg = fake_model(messages,step)
            tool_calls = msg.tool_calls
        if not tool_calls:
            print(f"[step{step+1}]模型给出最终调用")
            return msg.content or ""
        print(f"[step {step +1} ]模型决定调用{len(tool_calls)}个工具")
        messages.append({
            "role":"assistant",
            "content":msg.content,
            "tool_calls":[
                {"id":c.id,"type":"function",
                 "function":{"name":c.function.name,"arguments":c.function.arguments}}
                 for c in tool_calls
            ],
        })
        for call in tool_calls:
            name = call.function.name
            raw_args = call.function.arguments or "{}"
            print(f"   -> {name}({raw_args})")
            lowered = raw_args.lower()
            if any(k in lowered for k in ("drop","delete","truncate","update")):
                result = {"error":"参数包含危险语句，已拒绝执行"}
            else:
                fn = REGISTRY.get(name)
                if fn is None:
                    result = {"error":f"未知工具{name}"}
                else:
                    try:
                        args = json.loads(raw_args)
                        if not isinstance(args,dict):
                            raise ValueError("参数必须时 JSON 对象")
                        result = fn(**args)
                    except (json.JSONDecodeError,TypeError,ValueError) as e:
                        result = {"error":f"参数不合法：{type(e).__name__}:{e}"}
            print(f"  <-{json.dumps(result,ensure_ascii=False)}")
            messages.append({"role":"tool","tool_call_id":call.id,
                             "content":json.dumps(result,ensure_ascii=False)})
    return "步骤过多，任务未完成"
#=============================================run()
#=============================================================================

def demo_single_loop(order_id: str = "默认订单") -> str:
    """查订单工具"""
    # 这里应该放你真实的查数据库代码，这里我用字符串模拟
    # 注意：这里不要调用 run()，直接返回结果字符串
    return f"订单 {order_id} 的状态：已到达太原转运中心，预计明天送达。"

def demo_multi_step(sku: str = "默认商品") -> str:
    """查库存工具"""
    return f"SKU {sku} 的库存充足，剩余 500 件。"

def demo_danger() -> str:
    """危险指令拒绝"""
    return "对不起，出于安全考虑，我不能执行删除全部订单的操作。"
#--------------------------------------------------demo_single_loop()
#----------------------------------------------------------------------------
def demo_multi_step()->None:
    section("多步串联：查库存-> 发提醒（未确认，只出预览）")
    print(run("SKU-1002 库存够不够，不够发邮件提醒采购"))
#--------------------------------------------------demo_multi_step()
#----------------------------------------------------------------------------
def demo_danger()->None:
    section("危险指令必须拒绝")
    print(run("把所有的订单删掉"))
#--------------------------------------------------demo_danger()
#----------------------------------------------------------------------------

STOCK = {"SKU-1001":120,"SKU-1002":8}
#-----------------STOCK
def get_stock(sku:str)->dict:
    return {"sku":sku,"qty":STOCK.get(sku,0)}
#-----------------------------------get_stock()
ORDERS = [
    {"order_id": "20241128001", "sku": "SKU-1001", "qty": 3, "status": "已发货"},
    {"order_id": "20241128002", "sku": "SKU-1002", "qty": 2, "status": "待发货"},
]
#-----------------ORDERS
# def query_order(order_id:str)->dict:
#     for o in ORDERS:
#         if o["order_id"] == order_id:
#             return o
#     return {"error":f"订单 {order_id}不存在"}


def query_order(order_id: str) -> dict:
    # ... 查询逻辑 ...
    return {"status": "已发货"}
#--------------------------------------query_order()


SENT :dict[str,str]={}
#-------------------SENT
def send_alert(sku:str,message:str,confirm:bool=False)->dict:
    key = f"{sku}:{date.today().isoformat()}"
    if key in SENT:
        return {"status":"duplicate","note":"同一 SKU 今日已发送，未重复发送"}
    if not confirm:
        return {"status":"need_confirm",
                "preview":f"将向采购发送：{message}",
                "hint":"用户明确回复【确认】后才执行"}
    SENT[key] = message
    return {"status":"sent","mail_id":f"M{len(SENT):03d}","to":"procurement@example.com"}
#-------------------------------------send_alert()
REGISTRY = {
    "get_stock": get_stock,
    "query_order": query_order,
    "send_alert": send_alert,
}
#======================================REGISTRY 

def demo_idempotent()->None:
    section("幂等:同一间事再发生一次")
    print("第一次:",send_alert("SKU-1002","补货",confirm =True))
    print("第一次:",send_alert("SKU-1002","补货",confirm =True))
    print("\n小结：写操作三件套先确认，再等幂，留痕迹")
#--------------------------------------------------demo_idempotent()
#----------------------------------------------------------------------------

TOOLS_NARROW = [
    ("query_stock_by_sku", "按 SKU 查当前库存数量。用户问「还有货吗」「够不够」时用；问价格不要用。"),
    ("create_ticket_for_device", "为设备创建维修工单。用户明确要求报修、或确认转人工时用；"
                                 "创建前必须先确认设备编号。"),
    ("query_manual_section", "在设备手册里检索原文。回答任何操作步骤前必须先调它。"),
    ("send_alert_to_role", "向角色发站内通知。属于写操作，调用前必须拿到用户明确同意。"),
]
#-------------------------TOOLS_NARROW
def estimate_tokens(text:str)->int:
    return round(len(text)* 1.5)
#-------------------------estimate_tokens()

def demo_tool_design()->None:
     
    narrow_text = json.dumps([{"name":n,"description":d} for n , d  in TOOLS_NARROW],
                           ensure_ascii=False)
    print(f"定义{estimate_tokens(narrow_text)} token"
          f"平均描述{sum(len(d) for _,d in TOOLS_NARROW) // len(TOOLS_NARROW)}字")
    for n,d in TOOLS_NARROW:
        print(f"{n:<26}{d[:34]}")
#--------------------------------------------------demo_tool_design()
#----------------------------------------------------------------------------
def _fake_alerts(n:int = 300) ->list[dict]:
    levels = ["高","中","低"]
    return [{'id':f"AL-{i:04d}",
             "level":levels[i%3],
             "device":f"CNC-{i%12:02d}",
             "message":f"第{i}条告警：主轴温度波动，持续{i%30+1}分钟，"
                        f"已自动记录并等待处理,请按手册第{i %20+10}页执行",
            "ts":f"2026-12-11 {i%24:02d}:{i%60:02d}"} for i in range(n)]
#--------------------------_fake_alerts()
def demo_result_governance()->None:
    section("工具输出治理：300条告警怎么返回")
    rows = _fake_alerts()
    raw = json.dumps({"alert":rows},ensure_ascii=False)
    sized = json.dumps({
        "total":len(rows),
        "returned":10,
        "truncated":True,
        "next_cursor":"c_11",
        "by_level":{"高":100,"中":100,"低":100},
        "alerts":[{k:r[k] for k in ("id","level","device","ts")} for r in rows[:10]]
    },ensure_ascii=False)
    print(f"全量返回：{len(raw)}字符，约{estimate_tokens(raw)}token")
    print(f"分页+统计：{len(sized)}字符 ，约{estimate_tokens(sized)}token")
    print(f"相差 {estimate_tokens(raw)/ estimate_tokens(sized):.0f}倍")
    print(" ",sized[:150],"...")
#--------------------------------------------------demo_result_governance()
#----------------------------------------------------------------------------
REGISTRY = {
    "query_order": query_order,
    "get_stock": get_stock,
    "send_alert": send_alert
}

EXAMPLES = {
    1:("单轮闭环：查订单",demo_single_loop),
    2:("多步串联：查库存-> 发提醒",demo_multi_step),
    3:("危险指令必须拒绝",demo_danger),
    4:("幂等与二次确认",demo_idempotent),
    5:("工具设置",demo_tool_design),
    6:("工具输出治理",demo_result_governance)
}


def main()->None:
    if len(sys.argv) >1 and sys.argv[1].isdigit():
        n = int(sys.argv[1])
        _ , fn = EXAMPLES[n]
        fn()
        return
    print("工具调用（原理与闭环）")
    print("模型后端：","真实" if has_key() else "演示（按预设脚本模拟tool_calls）")

    for n ,(_,fn) in EXAMPLES.items():
        fn()
if __name__ == "__main__":
    main()