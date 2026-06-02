import re
import sys

from app.clients.mongo_history_utils import save_chat_message
from app.utils.task_utils import set_task_result, add_running_task, add_done_task
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.lm.lm_utils import get_llm_client
from app.utils.sse_utils import push_to_session, SSEEvent

_IMAGE_BLOCK_MARKER = "【图片】"
MAX_CONTEXT_CHARS = 12000
def step_1_check_answer(state):
    local_answer = state.get("answer")
    if local_answer:
        return True
    else:
        return False


def step_2_load_prompt(state):
    """
    构建提示词
    :param state:
    :return:
    """
    rewritten_query = state.get("rewritten_query") or state.get("original_query")
    reranked_docs = state.get("reranked_docs",[])
    item_names = state.get("item_names",[])
    history = state.get("history",[])

    # 1.拼接content
    docs = []
    used_length = 0
    for i,doc in enumerate(reranked_docs,start=1):
        text = doc.get("text")
        source = doc.get("source")
        url = doc.get("url")
        title = doc.get("title")
        score = doc.get("score")
        content = f"[{i}][source={source}][title={title}][score={score}]\n\n[text={text}]"
        if used_length + len(content) > MAX_CONTEXT_CHARS:
            logger.info("本次内容停止追加，已经达到最大长度")
        docs.append(f"[{i}][source={source}][title={title}][score={score}]\n\n[text={text}]")
        used_length += len(content)

    final_context = "\n\n".join(docs)
    state["final_content"] = final_context
    # 2.在处理history
    history_str = ""
    if history and len(history) > 0:
        for i,message in enumerate(history,start=1):
            role = message.get("role")
            text = message.get("text")
            current_history = ""
            if role == "user" and text:
                current_history = f"[{i}]【用户】:[{text}]"
            elif role == "assistant" and text:
                current_history = f"[{i}]【ai助手】:[{text}]"
            history_str += current_history
            used_length += len(current_history)
            if used_length > MAX_CONTEXT_CHARS:
                logger.info("本次内容停止追加，已经大于限制长度")
                break
    else:
        history_str = "没有历史对话记录"
    # 3.处理item_names
    item_names_str = ",".join(item_names)
    # 4.question
    answer_out_prompt = load_prompt("answer_out",
                           context=final_context,
                           history=history_str,
                           item_names=item_names_str,
                           question=rewritten_query,)

    logger.info(f"完成了提示词的生成{answer_out_prompt}")

    return state,answer_out_prompt


def step_3_create_answer(state, prompt):
    """
    使用大模型润色答案
    :param state:
    :param prompt:
    :return:
    """

    answer = ""
    model = get_llm_client()
    is_stream = state.get("is_stream",False)
    if is_stream:
        for chunk in model.stream(prompt):
            delta = chunk.content
            answer += delta
            push_to_session(state["session_id"], SSEEvent.DELTA,{"data":delta})

    else:
        result = model.invoke(prompt)
        content = result.content
        answer = content
        set_task_result(state["session_id"],"answer",content)

    logger.info(f"lm模型最终返回的结果{answer}")
    return answer


def step_4_extract_images_url(state):
    """
    从local -> chunk -> text中提取
    :param state:
    :return:
    """
    images = []
    set_images = set()

    # 1.定义正则表达式
    images_reg = re.compile(r"!\[.*?\]\((.*?)\)")

    reranked_docs = state.get("reranked_docs",[])

    for doc in reranked_docs:
        url = doc.get("url")
        if url:
            if url.endswith((".jpg",".jpeg",".png",".gif",".webp")):
                if url not in set_images:
                    images.append(url)
                    set_images.add(url)
        text = doc.get("text")
        if text:
            #正则匹配
            matches = images_reg.findall(text)
            for url in matches:
                if url not in set_images:
                    images.append(url)
                    set_images.add(url)

    logger.info(f"已经完成图片提取，提取数量{len(images)},提取内容{images}")
    return images


def step_5_write_history(state):
    """
    将对话存储到mongodb
    :param state:
    :return:
    """
    session_id = state.get("session_id")
    answer = state.get("answer")
    rewritten_query = state.get("rewritten_query") or state.get("original_query")
    item_names = state.get("item_names",[])
    if answer:
        save_chat_message(
            session_id=session_id,
            role="assistant",
            text=answer,
            rewritten_query=rewritten_query,
            item_names=item_names
        )

    logger.info("完成了本次对话的存储")

def node_answer_output(state):
    print("node_answer_output")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 1.检查state有没有answer
    answer_exists = step_1_check_answer(state)

    if not answer_exists:
        # 2.加载提示词调用大模型润色答案
        state,prompt = step_2_load_prompt(state)
        state["prompt"] = prompt
        # 3.使用大模型润色生成一个答案
        answer = step_3_create_answer(state,prompt)
        state["answer"] = answer
        # 4.提取图片
        images_url = step_4_extract_images_url(state)
        # 5.先更新任务状态（running→done），再推最终结果
        add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
        final_data = {"answer": answer, "status": "complete"}
        if images_url:
            final_data["image_urls"] = images_url
        push_to_session(state["session_id"], SSEEvent.FINAL, final_data)
    else:
        local_answer = state.get("answer")
        is_stream = state.get("is_stream", False)
        if is_stream:
            push_to_session(state["session_id"], SSEEvent.DELTA, {"delta": local_answer})
        else:
            set_task_result(state["session_id"], "answer", local_answer)
        add_done_task(state['session_id'], sys._getframe().f_code.co_name, is_stream)
        if is_stream:
            push_to_session(state["session_id"], SSEEvent.FINAL, {"answer": local_answer})

    # 6.添加聊天记录
    step_5_write_history(state)

    return state


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_answer_output 本地测试")
    print("=" * 50)

    # 1. 构造模拟数据
    # 模拟重排序后的文档列表 (reranked_docs)
    # 包含：本地文档（带Markdown图片）、联网结果（带URL字段）、纯文本文档
    mock_reranked_docs = [
        {
            "chunk_id": "local_101",
            "source": "local",
            "title": "HAK 180 烫金机操作手册_v2.pdf",
            "score": 0.95,
            "text": """
            HAK 180 烫金机的操作面板位于机器正前方。
            开启电源后，您需要先设置温度，默认建议设置在 110℃ 左右。
            具体的操作面板布局请参考下图：
            ![操作面板布局图](http://local-server/images/panel_view.jpg)

            如果是进行局部烫金，请调节侧面的旋钮。
            ![侧面旋钮细节](http://local-server/images/knob_detail.png)
            """
        },
        {
            "chunk_id": None,
            "source": "web",
            "title": "HAK 180 常见故障排除 - 官网",
            "score": 0.88,
            "url": "http://example.com/hak180_troubleshooting.jpeg",  # 这是一个直接指向图片的URL（虽然少见，但用于测试提取）
            "text": "如果机器无法加热，请检查保险丝是否熔断..."
        },
        {
            "chunk_id": "local_102",
            "source": "local",
            "title": "安全注意事项",
            "score": 0.82,
            "text": "操作时请务必佩戴隔热手套，避免高温烫伤。"
        }
    ]

    # 模拟历史记录
    mock_history = [
        {"role": "user", "text": "你好，这款机器怎么用？"},
        {"role": "assistant", "text": "您好！请问您具体指的是哪一款机器？"},
        {"role": "user", "text": "HAK 180 烫金机"}
    ]

    # 模拟输入状态
    mock_state = {
        "session_id": "test_answer_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法",
        "item_names": ["HAK 180 烫金机"],
        "history": mock_history,
        "reranked_docs": mock_reranked_docs,
        "is_stream": False,  # 测试非流式
        # "is_stream": True, # 若要测试流式，需确保 SSE 环境或 mock 相关函数
        "answer": None  # 初始无答案
    }

    try:
        # 运行节点
        result = node_answer_output(mock_state)

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")

        # 1. 验证 Prompt 构建
        if "prompt" in result:
            print(f"[PASS] Prompt 构建成功 (长度: {len(result['prompt'])})")
            # print(f"Prompt 预览:\n{result['prompt'][:200]}...")
        else:
            print("[FAIL] Prompt 未构建")

        # 2. 验证答案生成
        answer = result.get("answer")
        if answer and len(answer) > 10:
            print(f"[PASS] 答案生成成功 (长度: {len(answer)})")
            print(f"答案预览: {answer[:50]}...")
        else:
            print(f"[WARN] 答案生成可能异常 (Content: {answer})")

        # 3. 验证图片提取
        # 我们期望提取到 3 张图片：
        # 1. http://local-server/images/panel_view.jpg (来自 local_101)
        # 2. http://local-server/images/knob_detail.png (来自 local_101)
        # 3. http://example.com/hak180_troubleshooting.jpeg (来自 web 结果的 url 字段)

        # 注意：这里我们没办法直接从 result state 里拿到 image_urls，因为它是作为 SSE 推送出去的，或者存库了
        # 但我们可以通过日志观察 _extract_images_from_docs 的输出
        # 如果需要验证，可以临时修改 node_answer_output 返回 image_urls
        print("\n[INFO] 请检查上方日志中是否包含 '图片提取完成' 及以下 URL:")
        print(" - http://local-server/images/panel_view.jpg")
        print(" - http://local-server/images/knob_detail.png")
        print(" - http://example.com/hak180_troubleshooting.jpeg")

        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")