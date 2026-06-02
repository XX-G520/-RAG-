from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel
from app.lm.lm_utils import get_llm_client
from app.core.logger import logger
from app.query_process.agent.state import QueryGraphState
from app.utils.path_util import PROJECT_ROOT

class Score(BaseModel):
    score: int

def node_check_answer(state):
    llm = get_llm_client()
    final_content = state.get("final_content","")
    answer = state.get("answer","")
    if answer and final_content:
        logger.info(f"开始评分 | final_content长度: {len(final_content)} | answer长度: {len(answer)}")
        try:
            prompt = PromptTemplate.from_template(
                """
                你是一个RAG（检索增强生成）系统的质量评估专家。你的任务是根据检索到的文档，对系统的最终回复给出一个总体质量评分。
                ## 核心原则
                - 回复必须基于检索到的文档
                - 分数为1-10的整数，10分表示完全准确且完整
                ## 检索资料
                {final_content}
                ## RAG系统回答
                {answer}
                ## 评分要求
                请严格**只**输出一个JSON对象，格式如下，**不允许**包含任何其他文字、解释、代码块标记或换行：
                {{"score": 整数}}
                """,
            )

            last_prompt = prompt.format(final_content=final_content,answer=answer)

            response = llm.invoke(last_prompt,
                                  extra_body={
                                    "response_format": {"type": "json_object"}
                                    })
            result = Score.model_validate_json(str(response.content))
            state["check_answer"] = response.content
            logger.info(response.content)
        except Exception as e:
            logger.exception(f"node_check_answer节点出现错误: {e}")
    else:
        logger.error(f"final_content或着answer无数据")
    return state

if __name__ == "__main__":
    state = QueryGraphState(
        final_content="""
          [1]HAK 180 烫金机的操作面板位于机器正前方。
            开启电源后，您需要先设置温度，默认建议设置在 110℃ 左右。
            具体的操作面板布局请参考下图：
            ![操作面板布局图](http://local-server/images/panel_view.jpg)

            [2]如果是进行局部烫金，请调节侧面的旋钮。
            ![侧面旋钮细节](http://local-server/images/knob_detail.png)
            
            [3]如果机器无法加热，请检查保险丝是否熔断...
            
            [4]操作时请务必佩戴隔热手套，避免高温烫伤。
        """,
        answer = """
        
        1. **开启电源**：首先确保机器已正确连接电源，按下电源开关开启设备。

        2. **设置温度**：开机后，建议将烫金温度设置在 110℃ 左右。可通过操作面板上的温度调节功能进行设定。

        3. **查看操作面板布局**：操作面板位于机器正前方，具体布局请参考以下示意图：
        ![操作面板布局图](http://local-server/images/panel_view.jpg)

        4. **局部烫金调节**：若需进行局部烫金，可调节机器侧面的旋钮来控制烫金区域的范围或压力。

        5. **安全注意事项**：操作过程中务必佩戴隔热手套，防止高温部件造成烫伤。"""
    )
    state = node_check_answer(state)
    logger.info(state)