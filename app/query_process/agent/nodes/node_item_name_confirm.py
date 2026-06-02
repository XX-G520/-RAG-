import json
import re
import sys

from langchain_core.messages import HumanMessage

from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from app.clients.mongo_history_utils_new import get_recent_messages, save_chat_message
from app.conf.milvus_config import milvus_config

from app.core.logger  import logger
from app.core.load_prompt import load_prompt
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.task_utils import add_running_task, add_done_task


def step_3_llm_item_names_and_rewritten_query(original_query, history_chats):
    """
    根据历史记录识别item_names和重写问题
    :param original_query: 原问题
    :param history_chats: 历史记录
    :return: {
    item_names: [],
    rewritten_query: 问题
    }
    """
    # 1.准备提示词
    history_text = ""
    for history_chat in history_chats:
        history_text += f"聊天角色:{history_chat['role']},回答内容: {history_chat['text']},重写问题:{history_chat['rewritten_query']},关联主体:{','.join(history_chat['item_names'])}时间:{history_chat['ts']}\n"
    prompt = load_prompt("rewritten_query_and_itemnames",history_text = history_text,query = original_query)
    # 2.模型调用
    llm_client = get_llm_client(json_mode=True)
    message = [
        HumanMessage(content=prompt)
    ]
    # 3.结果解析
    response = llm_client.invoke(message)
    content = response.content
    if content.startswith("```JSON"):
        content = content.replace("```JSON", "").replace("```", "").strip()
    dict_content = json.loads(content)
    # 4.封装返回
    if "item_names" not in dict_content:
        dict_content["item_names"] = []
    if "rewritten_query" not in dict_content:
        dict_content["rewritten_query"] = original_query


    logger.info(f"已经完成item_name的提取和问题的重写,结果为{dict_content}")
    return dict_content


def step_4_query_milvus_item_names(item_names):
    """
    查询向量数据库,进行item_name的确认
    :param item_names:
    :return:
    """
    final_results = []
    # 1.获取milvu客户端
    milvus_client = get_milvus_client()
    # 2.将item_names转成向量（创建稠密和稀疏）
    embeddings = generate_embeddings(item_names)
    # 3.进行混合查询
    for index,item_name in enumerate(item_names):
        dense_vector = embeddings['dense'][index]
        sparse_vector = embeddings['sparse'][index]
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
        )

        response = hybrid_search(
            client=milvus_client,
            collection_name=milvus_config.item_name_collection,
            reqs=reqs,
            ranker_weights=(0.9,0.1),
            norm_score=True,
            output_fields=["item_name"]
        )
        matches = []
        if response and len(response) > 0:
            for hit in response[0]:
                hit_name = getattr(hit.entity, 'item_name', None)
                score = hit.distance  # 相似度分数`
                if hit_name:
                    matches.append(
                        {
                            "item_name": hit_name,
                            "score": score,
                        }
                    )
    # 4.提取查询结果
        final_results.append({
            "extracted": item_name,#模型给的
            "matches": matches,#检索到的
        })
    # 5.封装返回数据

    logger.info(f"查询向量数据库的结果{final_results}")
    return final_results


def step_5_confirmed_and_optional_item_name(query_milvus_results):
    """
    通过向量数据库查询的item_name根据分数选择确定的和可选择的item_name
    :param query_milvus_results: [extracted:"",[{item_name:"",score:0},{item_name:"",score:0}]]
    :return: {
        confirmed_item_names: [],
        optional_item_names: [],
    }
    评分:
    0.85:确定
    0.60:可选择
    """
    # 1.准备两个列表一个确认一个可选
    confirmed_item_names = []
    optional_item_names = []
    # 2.循环处理元数据
    for query_milvus_result in query_milvus_results:
        extracted_name = query_milvus_result.get('extracted',"")
        matches = query_milvus_result.get('matches',[])
        # 3.进行分数排序
        matches.sort(key=lambda x:x['score'],reverse=True)
        high_score_matches = [x for x in matches if x.get('score',0) >= 0.85]
        middle_score_matches = [x for x in matches if x.get('score',0)>=0.60]
        # 4.处理高分的列表
        if len(high_score_matches) == 1 :
            confirmed_item_names.append(high_score_matches[0].get('item_name'))
            continue
        if len(high_score_matches) > 1 :
            same_name_item = None
            for item in high_score_matches:
                if item.get('item_name',"") == extracted_name:
                    same_name_item = item

            if not same_name_item:
                same_name_item = high_score_matches[0]
            confirmed_item_names.append(same_name_item.get('item_name'))
            continue

        # 5.处理中档可选分数列表，可以多带几个
        if len(middle_score_matches) > 0:
            for item in middle_score_matches[0:2]:
                optional_item_names.append(item.get('item_name',""))
            continue
        
        logger.info(f"没有匹配到item_name，忽略{extracted_name}")
    # 6.处理返回结果
    confirmed_item_names = list(set(confirmed_item_names))
    optional_item_names = list(set(optional_item_names))
    results = {
        "confirmed_item_names": confirmed_item_names,
        "optional_item_names": optional_item_names,
    }
    
    logger.info(f"处理结果为:{results}")
    return results


def step_6_deal_list(state,item_results, history_chats,rewritten_query):
    """
    根据集合中的数据判断是否需要提供answer
    :param state:
    :param item_results:
    :param history_chats:
    :param rewritten_query:
    :return:
    """

    # 1.先获取两个集合
    confirmed_item_names = item_results.get("confirmed_item_names")
    optional_item_names = item_results.get("optional_item_names")
    # 2.确认集合有数据
    if len(confirmed_item_names) > 0 :
        state['item_names'] = confirmed_item_names
        state['rewritten_query'] = rewritten_query
        state['history'] = history_chats
        if "answer" in state:
            del state["answer"]
        logger.info(f"有确定的item_name{confirmed_item_names}")
        return state
    # 3.确认集合没数据处理可选集合
    if len(optional_item_names) > 0 :
        option_names = '、'.join(optional_item_names)
        answer = f"您是想咨询以下哪个商品{option_names}，请下次提问明确商品"
        state["answer"] = answer
        logger.info(f"有可选的item_name{optional_item_names}")
        return state
     # 4.都没数据在处理
    answer = f"没有匹配任何的商品名，请重新提问!"
    state["answer"] = answer
    logger.info("没有匹配的item_name")
    return state

def node_item_name_confirm(state):
    """
    节点功能：确认用户问题中的核心商品名称。
    输入：state['original_query']
    输出：更新 state['item_names']
    """
    print(f"---node_item_name_confirm---开始处理")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])

    # 1.获取历史聊天记录
    history_chats = get_recent_messages(session_id=state["session_id"],limit=10)
    # 3.利用模型llm -> 1.提取item_name,2.重写问题,
    #问题重写的意义
    """
    1.清除他他他这样的歧义，明确主体 item_name
    2.补全上下文
    3.去掉口语和冗余
    4.润色问题，增加召回率
    """
    item_names_and_rewritten_query = step_3_llm_item_names_and_rewritten_query(state["original_query"],history_chats)
    item_names = item_names_and_rewritten_query.get("item_names",[] )
    rewritten_query = item_names_and_rewritten_query.get("rewritten_query","")

    if len(item_names) > 0:

        # 4.对item_name进行向量化查询匹配对应的item_name
        query_milvus_results = step_4_query_milvus_item_names(item_names)

        # 5.区分出确定的item_name或者可选择的item_name
        # 参数:query_milvus_results
        # 返回值是匹配到的可选择的和确认的item_name
        # return: {
        #         confirmed_item_names: [],
        #         optional_item_names: [],
        #     }
        item_results = step_5_confirmed_and_optional_item_name(query_milvus_results)
        state = step_6_deal_list(state,item_results,history_chats,rewritten_query)
    else:
        answer = f"没有匹配任何的商品名，请重新提问!"
        state["answer"] = answer
        logger.info("没有匹配的item_name")

    # # 7.记录本次的聊天对话

    message_id = save_chat_message(
        session_id = state["session_id"],
        role = "user",
        text = state.get("original_query",""),
        rewritten_query = state.get("rewritten_query",""),
        item_names = state.get("item_names",[]),
        images_url=state.get("images_url",[]),
    )

    add_done_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])
    print(f"---node_item_name_confirm---处理结束")

    return state


if __name__ == "__main__":
    # 模拟输入状态
    mock_state = {
        "session_id": "test_session_001",
        "original_query": "华为手机怎么用？",
        "is_stream": False
    }

    print(">>> 开始测试 node_item_name_confirm...")
    try:
        # 运行节点
        result_state = node_item_name_confirm(mock_state)

        print("\n>>> 测试完成！最终状态:")
        print(json.dumps(result_state, indent=2, ensure_ascii=False,default=str))

        # 简单验证
        if result_state.get("item_names"):
            print(f"\n[PASS] 成功提取并确认商品名: {result_state['item_names']}")
        else:
            print(f"\n[WARN] 未确认到商品名 (可能是向量库无匹配或LLM未提取)")

    except Exception as e:
        print(f"\n[FAIL] 测试运行出错: {e}")