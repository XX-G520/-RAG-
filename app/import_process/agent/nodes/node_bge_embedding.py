import sys

from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import generate_embeddings
from app.utils.task_utils import add_running_task, add_done_task


def node_bge_embedding(state: ImportGraphState):
    function_name = sys._getframe().f_code.co_name
    from app.core.logger import logger
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'], function_name)

    try:
        chunks = state.get('chunks')
        if not chunks or not isinstance(chunks, list):
            logger.error(">>>chunks数据无效，请检查数据格式")
            raise ValueError(">>>chunks数据无效，请检查数据格式")

        # 2.给每个chunk生成向量
        final_chunks = []
        batch_size = 5
        for i in range(0, len(chunks), batch_size):
            # 定义一个变量保存当前批次的字符串
            current_texts = []

            for item in chunks[i:min(i + batch_size, len(chunks))]:
                item_name = item.get('item_name')
                item_content = item.get('content')

                item_text = f"商品:{item_name},内容介绍:{item_content}"
                current_texts.append(item_text)

            result = generate_embeddings(current_texts)
            for i,chunk in enumerate(chunks[i:min(i + batch_size, len(chunks))]):
                chunk_item = chunk.copy()
                chunk_item['dense_vector'] = result['dense'][i]
                chunk_item['sparse_vector'] = result['sparse'][i]
                final_chunks.append(chunk_item)

        state['chunks'] = final_chunks

    except Exception as e:
        logger.error(f"发生异常{e}")
        raise
    finally:
        logger.info(f">>>[{function_name}]结束执行了！现在的状态为 : {state}")
        add_done_task(state['task_id'], function_name)
    return state