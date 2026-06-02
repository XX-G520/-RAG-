import os.path
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from pymilvus import DataType

from app.clients.milvus_utils import get_milvus_client
from app.conf.milvus_config import milvus_config
from app.conf.utils.escape_milvus_string_utils import escape_milvus_string
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.task_utils import add_running_task, add_done_task

"""
1.参数校验
2.构建上下文环境
3.调用模型
4.修改state中的chunks
5.将item_name生成向量(稠密/稀疏)
6.将item_name的向量存储到向量数据库(id,file_title,item_name,稠密向量,稀疏向量)
"""
CONTEXT_TOTAL_MAX_CHARS = 2500

DEFAULT_ITEM_NAME_CHUNK_K = 5

SINGLE_CHUNK_CONTENT_MAX_LEN = 800

def step_1_get_chunks(state):
    """
    获取chunks和file_title
    :param state:
    :return:
    """
    chunks = state.get('chunks')
    file_title = state.get('file_title')
    if not chunks:
        raise ValueError("chunks没有值无法继续进行")
    if not file_title:
    #     file_title没有值
        file_title = os.path.basename(state.get('md_path')).split('.')[0]
        logger.info(f"file_title没有内容，补充内容为{file_title}")
        state['file_title'] = file_title
    return file_title,chunks

def step_2_build_context(chunks):
    """
    根据chunks切面的content内容进行分拼接!
    最多截取前top5字符串数量不超过2500
    截取内容处理
    :param chunks:
    :return:
    """
    parts = []#存储处理后的切片
    total_chars = 0
    for index , chunk in enumerate(chunks[:DEFAULT_ITEM_NAME_CHUNK_K],start=1):
        chunk_title = chunk["title"]
        chunk_content = chunk["content"]
        data = f"切片:{index},标题:{chunk_title},内容:{chunk_content}"
        parts.append(data)
        total_chars += len(data)
        if total_chars >= CONTEXT_TOTAL_MAX_CHARS:
            logger.info(f"已经达到最大字符数{total_chars}，停止拼接")
            break
    content = "\n\n".join(parts)
    final_context = content[:CONTEXT_TOTAL_MAX_CHARS]
    return final_context


def step_3_call_llm(context, file_title):
    """
    向模型调用获取item_name
    :param context:
    :param file_title:
    :return:
    """
    # 1.构建提示词
    human_prompt = load_prompt("item_name_recognition",file_title=file_title,context=context)
    system_prompt = load_prompt("product_recognition_system")
    # 2.获取模型对象
    llm = get_llm_client(json_mode=False)
    Messages = [
        HumanMessage(content=human_prompt),
        SystemMessage(content=system_prompt),
    ]
    # 3.执行调用
    response = llm.invoke(Messages)
    # 4.阶段判断和完成
    item_name = response.content
    # 5.返回结果
    if item_name:
        return item_name
    else:
        return file_title

def step_4_update_chunks_and_state(state, item_name, chunks):
    """
    给state的chunks和item_name赋值
    :param state:
    :param item_name:
    :param chunks:
    :return:
    """
    state['item_name'] = item_name
    for chunk in chunks:
        chunk['item_name'] = item_name
    state['chunks'] = chunks
    logger.info(f"完成了chunks和state[item_name]的赋值和修改")

def step_5_generate_embeddings(item_name):
    """
    对item_name生成稀疏和稠密向量
    :param item_name:
    :return: dense_vector,sparse_vector
    """
    result =  generate_embeddings([item_name])
    dense_vector,sparse_vector = result["dense"][0], result["sparse"][0]
    return dense_vector,sparse_vector


def step_6_save_to_vector_db(file_title, item_name, dense_vector, sparse_vector):
    """
    将向量和对应字段保存到向量数据库中
    :param file_title:
    :param item_name:
    :param dense_vector:
    :param sparse_vector:
    :return:
    """
     # 1.获取milvus的客户端
    milvus_client = get_milvus_client()
    # 2.判断是否存在集合(表)，不存在就创建集合(表)
    if not milvus_client.has_collection(collection_name=milvus_config.item_name_collection):
        schema = milvus_client.create_schema(
            auto_id = True,
            enable_dynamic_field = True,
        )
        schema.add_field(field_name="pk",datatype=DataType.INT64,is_primary=True,auto_id=True)
        schema.add_field(field_name="file_title",datatype=DataType.VARCHAR,max_length=65535)
        schema.add_field(field_name="item_name",datatype=DataType.VARCHAR,max_length=65535)
        schema.add_field(field_name="dense_vector",datatype=DataType.FLOAT_VECTOR,dim = 1024)
        schema.add_field(field_name="sparse_vector",datatype=DataType.SPARSE_FLOAT_VECTOR)
        # 配置索引
        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="HNSW",
            metric_type="COSINE",
            params= {
                'M': 16,
                'efConstruction': 200,
            }
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={
                "inverted_index_algo":"DAAT_MAXCORE"
            }
        )
        milvus_client.create_collection(collection_name=milvus_config.item_name_collection,schema=schema,index_params=index_params)
    # 3.把之前的脏数据删除
    #选中集合
    milvus_client.load_collection(collection_name=milvus_config.item_name_collection)
    milvus_client.delete(
        collection_name=milvus_config.item_name_collection,
        filter=f"item_name=='{item_name}'"
    )
    # 4.向集合插入最新的item_name和对应向量
    item = {
        "file_title": file_title,
        "item_name": item_name,
        "dense_vector": dense_vector,
        "sparse_vector": sparse_vector,
    }
    milvus_client.insert(
        collection_name=milvus_config.item_name_collection,
        data=[item]
    )
    milvus_client.load_collection(collection_name=milvus_config.item_name_collection)

    logger.info(f"{item_name}已经保存到milvus向量数据库中")


def node_item_name_recognition(state: ImportGraphState ):
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'], function_name)
    try:
        # 1.参数校验
        file_title,chunks = step_1_get_chunks(state)
        # 2.构建上下文环境
        context = step_2_build_context(chunks)
        # 3.调用模型
        item_name = step_3_call_llm(context,file_title)
        # 4.修改state中的chunks，item_name
        step_4_update_chunks_and_state(state,item_name,chunks)
        # 5.将item_name生成向量(稠密/稀疏)
        dense_vector,sparse_vector = step_5_generate_embeddings(item_name)
        # 6.将item_name的向量存储到向量数据库(id, file_title, item_name, 稠密向量, 稀疏向量)
        step_6_save_to_vector_db(file_title,item_name,dense_vector,sparse_vector)
    except Exception as e:
        logger.error(f"发生异常{e}")
    finally:
        logger.info(f">>>[{function_name}]结束执行了！现在的状态为 : {state}")
        add_done_task(state['task_id'], function_name)
    return state
def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # 4. 验证Milvus存储（可选）
        milvus_client = get_milvus_client()
        collection_name = os.environ.get("ITEM_NAME_COLLECTION")
        if milvus_client and collection_name:
            milvus_client.load_collection(collection_name)
            # 检索测试结果
            item_name = result_state.get('item_name')
            safe_name = escape_milvus_string(item_name)
            res = milvus_client.query(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"',
                output_fields=["file_title", "item_name"]
            )
            logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()