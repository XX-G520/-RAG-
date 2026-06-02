import sys

from app.clients.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from app.conf.milvus_config import milvus_config
from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger
from app.lm.embedding_utils import generate_embeddings


def node_search_embedding(state):
    """
    进行向量内容检索
    :param state:
    :return: {
        "embedding_chunks":[chunks]
    }
    """
    print("向量内容检索--- 开始处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state.get("is_stream"))
    # 1.先从state获取参数
    query = state.get("rewritten_query")
    item_names = state.get("item_names","")

    # 3.将重写的问题生成向量化
    embedding = generate_embeddings([query])
    # 4.进行向量数据库检索
    hybrid_search_requests = create_hybrid_search_requests(
        dense_vector=embedding['dense'][0],
        sparse_vector=embedding['sparse'][0],
        expr=f"item_name in {item_names}"
    )

    milvus_client = get_milvus_client()
    resp = hybrid_search(
        client=milvus_client,
        collection_name=milvus_config.chunks_collection,
        reqs=hybrid_search_requests,
        ranker_weights=[0.9,0.1],
        norm_score=True,
        limit=5,
        output_fields=["chunk_id","content","file_title","title","parent_title","item_name"]
    )

    embedding_chunks = resp[0] if resp else []

    add_done_task(state["session_id"], sys._getframe().f_code.co_name,state.get("is_stream"))
    print("向量内容检索--- 处理结束---")
    return {"embedding_chunks":embedding_chunks}


if __name__ == "__main__":
    # 模拟测试数据
    test_state = {
        "session_id": "test_search_embedding_001",
        "rewritten_query": "HAK 180 烫金机使用说明",  # 模拟改写后的查询
        "item_names": ["HAK 180 烫金机"],  # 模拟已确认的商品名
        "is_stream": False
    }

    print("\n>>> 开始测试 node_search_embedding 节点...")
    try:
        # 执行节点函数
        result = node_search_embedding(test_state)
        logger.info(f"检索结果汇总：{result}")
        # 验证结果
        chunks = result.get("embedding_chunks", [])
        print(f"\n>>> 测试完成！检索到 {len(chunks)} 条结果")

        if chunks:
            print("\n>>> Top 1 结果详情:")
            for top1 in chunks:
                # 打印关键字段（注意：entity字段可能包含具体业务数据）
                print(f"ID: {top1.get('id')}")
                print(f"Distance: {top1.get('distance')}")
                entity = top1.get('entity', {})
                print(f"Item Name: {entity.get('item_name')}")
                print(f"Content Preview: {entity.get('content', '')}................")
        else:
            print("\n>>> 警告：未检索到任何结果，请检查 Milvus 数据或 item_names 是否匹配")

    except Exception as e:
        logger.error(f"测试运行失败: {e}", exc_info=True)