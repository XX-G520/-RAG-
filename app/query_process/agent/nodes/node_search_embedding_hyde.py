import sys

from langchain_core.messages import HumanMessage

from app.clients.milvus_utils import create_hybrid_search_requests, hybrid_search, get_milvus_client
from app.conf.milvus_config import milvus_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.task_utils import  add_done_task,add_running_task


def step_1_create_hyde_doc(rewritten_query):
    llm = get_llm_client()
    hyde_prompt = load_prompt("hyde_prompt",rewritten_query=rewritten_query)
    messages = [
        HumanMessage(content=hyde_prompt)
    ]
    response = llm.invoke(messages)
    hyde_doc = response.content
    logger.info(f"使用模型生成假设性答案,问题:{rewritten_query},答案：{hyde_doc}")
    return hyde_doc

def step_2_search_embedding_hyde(rewritten_query,hyde_doc,item_names):
    """
    根据假设性答案和问题进行查询数据库
    :param rewritten_query:
    :param hyde_doc:
    :param item_names:
    :return:
    """
    query_str = rewritten_query + hyde_doc

    embeddings = generate_embeddings([query_str])

    reqs = create_hybrid_search_requests(
        dense_vector=embeddings['dense'][0],
        sparse_vector=embeddings['sparse'][0],
        expr=f"item_name in {item_names}",
    )

    milvus_client = get_milvus_client()
    resp = hybrid_search(
        client=milvus_client,
        collection_name=milvus_config.chunks_collection,
        reqs=reqs,
        ranker_weights=[0.8,0.2],
        output_fields=["chunk_id","content","file_title","title","parent_title","item_name"]
    )

    result = resp[0] if resp else None
    logger.info(f"假设性问题检索结果: {result}")

    return result

def node_search_embedding_hyde(state):
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """
    print("---HyDE 开始处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 搜索假设性答案
    # 1.提取参数
    item_names = state.get("item_names")
    rewritten_query = state.get("rewritten_query")
    # 2.调用模型生成假设性答案
    hyde_doc = step_1_create_hyde_doc(rewritten_query)
    # 3.问题加答案检索
    resp = step_2_search_embedding_hyde(rewritten_query,hyde_doc,item_names)
    # 4.赋值返回
    # ...
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    print("---HyDE 处理结束---")

    return {"hyde_embedding_chunks":resp}


if __name__ == "__main__":
    # 本地测试代码
    print("\n" + "=" * 50)
    print(">>> 启动 node_search_embedding_hyde 本地测试")
    print("=" * 50)

    # 模拟输入状态
    mock_state = {
        "session_id": "test_hyde_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤是什么？",
        "item_names": ["HAK 180 烫金机"],
        "is_stream": False
    }

    try:
        # 运行节点
        result = node_search_embedding_hyde(mock_state)

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        print(f"HyDE Doc Generated: {bool(result.get('hyde_doc'))}")
        if result.get("hyde_doc"):
            print(f"Doc Preview: {result.get('hyde_doc')[:50]}...")

        chunks = result.get("hyde_embedding_chunks", [])
        print(f"Chunks Found: {len(chunks)} , chunks内容：{chunks}")
        if chunks:
            print(f"Top Chunk Score: {chunks[0].get('distance')}")
        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")