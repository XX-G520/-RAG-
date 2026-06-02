import sys

from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger
from app.lm.reranker_utils import get_reranker_model

RERANK_MAX_TOPK = 10
RERANK_MIN_TOPK = 1
RERANK_GAP_RATIO = 0.25
RERANK_GAP_ABS = 0.5


def step_1_merge_rrf_mcp(state):
    """
    将rrf和mcp获取的数据进行转换
    :param state:
    :return:
    """
    rrf_chunks = state.get("rrf_chunks",[])
    mcp_chunks = state.get("web_search_docs",[])
    chunks_list = []
    for chunk in rrf_chunks:
        entity = chunk.get("entity")
        chunk_id = entity.get("chunk_id")
        content = entity.get("content")
        title = entity.get("title")
        chunks_list.append(
            {
                "chunk_id": chunk_id,
                "text": content,
                "title": title,
                "source":"local",
                "url":"",
            }
            )
    for doc in mcp_chunks:
        text = doc.get("snippet")
        url = doc.get("url")
        title = doc.get("title")
        chunks_list.append(
            {
                "chunk_id": "",
                "text": text,
                "title": title,
                "source":"web",
                "url":url,
            }
        )
    logger.info(f"多路数据融合最终结果为{chunks_list}")
    return chunks_list


def step_2_rerank_doc_list(doc_list, state):
    """
    对所有来源的数据进行精排序打分
    :param doc_list:
    :param state:
    :return:
    """
    rewritten_query = state.get("rewritten_query") or state.get("original_query")
    text_list = [doc.get("text") for doc in doc_list]

    rerank = get_reranker_model()
    questions_pairs = [[rewritten_query,text] for text in text_list]

    scores = rerank.compute_score(questions_pairs,normalize=True)
    doc_list_with_scores = []
    for score,doc in zip(scores,doc_list):
        doc["score"] = score
        doc_list_with_scores.append(doc)

    #排序
    doc_list_with_scores.sort(key=lambda x: x["score"],reverse=True)

    logger.info(f"已经完成排序和打分，最终结果为{doc_list_with_scores}")
    return doc_list_with_scores


def step_3_topk_and_app(rerank_score_list):
    max_topk = RERANK_MAX_TOPK  # 至多获取的元素的数量
    min_topk = RERANK_MIN_TOPK  # 至少获取的元素的数量
    gap_ratio = RERANK_GAP_RATIO    # 断崖的百分比
    gap_abs = RERANK_GAP_ABS    # 断崖的分数
    # 1.确定最多取多少个
    topk = min(max_topk,len(rerank_score_list))
    # 2.循环处理数据列表，进行双指针处理和比较
    if topk > min_topk:
        for index in range(min_topk-1,topk-1):
            score_1 = rerank_score_list[index].get("score",0.0)
            score_2 = rerank_score_list[index+1].get("score",0.0)

            gap = score_1 - score_2

            rel = gap / (score_1 + 1e-6)
            if rel > gap_ratio or gap > gap_abs:
                logger.info(f"数据集合{index}和{index+1}发生断崖，结束循环")
                topk = index + 1
                break

    topk_doc_list = rerank_score_list[:topk]

    logger.info(f"最终截取的长度{topk}截取的内容:{topk_doc_list}")

    return topk_doc_list


def node_rerank(state):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    print("---Rerank处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 1.非同源数据进行合并
    doc_list = step_1_merge_rrf_mcp(state)
    # 2.rerank精排序
    rerank_score_list = step_2_rerank_doc_list(doc_list,state)
    # 3.启动算法求topk
    final_doc_list = step_3_topk_and_app(rerank_score_list)
    # 4.把结果装入state
    state["reranked_docs"] = final_doc_list

    # ...
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_rerank 本地测试")
    print("=" * 50)

    # 1. 模拟数据
    # 1.1 RRF 本地文档数据
    mock_rrf_chunks = [
        {"entity":{"chunk_id": "local_1", "content": "RRF是一种倒数排名融合算法", "title": "算法介绍", "score": 0.9}},
        {"entity":{"chunk_id": "local_2", "content": "BGE是一个强大的重排序模型", "title": "模型介绍", "score": 0.8}},
        {"entity":{"chunk_id": "local_3", "content": "无关的测试文档内容", "title": "测试文档", "score": 0.1}}  # 预期低分
    ]

    # 1.2 MCP 联网搜索数据
    mock_web_docs = [
        {"title": "Rerank技术详解", "url": "http://web.com/1", "snippet": "Rerank即重排序，常用于RAG系统的第二阶段"},
        {"title": "无关网页", "url": "http://web.com/2", "snippet": "今天天气不错，适合出去游玩"}  # 预期低分
    ]

    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",  # 查询意图：想了解这两个算法
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False
    }

    try:
        # 运行节点
        result = node_rerank(mock_state)
        reranked = result.get("reranked_docs", [])

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        print(f"输入文档总数: {len(mock_rrf_chunks) + len(mock_web_docs)}")
        print(f"输出文档总数: {len(reranked)}")
        print("-" * 30)

        print("最终排名:")
        for i, doc in enumerate(reranked, 1):
            print(f"Rank {i}: Source={doc.get('source')}, Score={doc.get('score'):.4f}, Text={doc.get('text')[:20]}...")

        # 验证逻辑：
        # 预期 "local_1", "local_2", "Rerank技术详解" 分数较高
        # 预期 "local_3", "无关网页" 分数较低，可能被截断或排在最后

        top1_score = reranked[0].get("score")
        if top1_score > 0:
            print("\n[PASS] Rerank 打分正常")
        else:
            print("\n[FAIL] Rerank 打分异常 (均为0或负数)")

        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")