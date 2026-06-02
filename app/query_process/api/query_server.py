import uuid

import uvicorn
from fastapi import Request

from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, BackgroundTasks, Body
from openai import BaseModel
from pydantic import Field
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from app.clients.mongo_history_utils_new import get_recent_messages, clear_history
from app.utils.sse_utils import create_sse_queue, sse_generator
from app.utils.task_utils import get_task_result, update_task_status, get_task_status, clear_task
from app.core.logger import logger
from app.query_process.agent.main_graph import query_app
from app.query_process.agent.state import QueryGraphState
from app.utils.path_util import PROJECT_ROOT

app = FastAPI(
    title="query server",
    description="智能文档处理问答系统"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

#健康查询
@app.get("/health")
async def health():
    logger.info("出发后台检查接口，状态正常")
    return {"status": "ok"}

#获取前端页面
@app.get("/chat")
async def chat_html():

    chat_html_path = PROJECT_ROOT / 'app' / 'query_process' / 'page' / 'chat.html'
    print("chat_html_path:",chat_html_path)
    if not chat_html_path.exists():
        raise HTTPException(status_code=404,detail="chat.html文件不存在")
    return FileResponse(chat_html_path)

#发起提问接口
class QueryRequest(BaseModel):
    query: str = Field(...,title="查询内容必须传递")
    session_id: str = Field(None,title="会话id可以不传，后台uuid生成一个")
    is_stream:bool = Field(False,title="是否流式返回结果")

def run_query_graph(query: str, session_id: str, is_stream: bool):
    # 清理可能残留的旧任务数据
    clear_task(session_id)
    # 把当前任务加入到队列中sse可以取到
    print("57=====",session_id)
    update_task_status(session_id, "processing", is_stream)
    state = QueryGraphState(
        session_id=session_id,
        is_stream=is_stream,
        original_query=query
    )
    try:
        query_app.invoke(state)
        update_task_status(session_id, "completed", is_stream)
    except Exception as e:
        logger.exception(f"---session_id : {session_id}---查询流程出现异常,{str(e)}")
        update_task_status(session_id, "failed", is_stream)


@app.post("/query")
async def query(background_tasks: BackgroundTasks,query_request: QueryRequest = Body(...)):
    query: str = query_request.query
    session_id: str = query_request.session_id if query_request.session_id else str(uuid.uuid4())
    is_stream: bool = query_request.is_stream
    if is_stream:

        create_sse_queue(session_id)

        background_tasks.add_task(run_query_graph,query,session_id,is_stream)

        logger.info(f"query: {query} 已经开启了异步和流式处理")
        return {
            "session_id": session_id,
            "message":"本次查询处理中..."
        }

    else:
        run_query_graph(query, session_id, is_stream)

        answer = get_task_result(session_id,"answer","")
        logger.info(f"query: {query} 已经开启了同步处理，处理结果为{answer}")

        return {
            "answer": answer,
            "session_id": session_id,
            "message":"本次查询处理完毕",
            "done_list":[]

        }

@app.get("/stream/{session_id}")
async def stream(session_id: str,request:Request):
    return StreamingResponse(
        sse_generator(session_id,request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/history/{session_id}")
async def history(session_id: str,limit:int = 10 ):
    chats = get_recent_messages(session_id,limit)

    logger.info(f"查询历史对话:session_id:{session_id},查询数据为:{chats}")

    return {
        "session_id": session_id,
        "items": chats,
    }

@app.delete("/history/{session_id}")
async def history(session_id: str):
    delete_count = clear_history(
        session_id,
    )
    logger.info(f"删除历史对话session_id: {session_id},删除了{delete_count}条数据")

    return {
        "delete_count": delete_count,
        "message":f"{session_id}的聊天数据删除成功"
    }



if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)