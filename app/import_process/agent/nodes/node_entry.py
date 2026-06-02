import os
import sys


from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task, add_done_task


def node_entry(state: ImportGraphState):
    # 记录任务状态给前端
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'],function_name)

    # 1.接收local_file_path判断状态
    local_file_path = state['local_file_path']
    if not local_file_path:
        logger.error(f"{function_name}检查发现没有输入文件，无法解析")
        return state
    # 2.根据local_file_path的文件名判断是.pdf还是.md
    # 将state参数(is_md_read_enabled/id_pdf_read_enabled)进行修改
    # md_path/pdf_path将地址给对应的参数
    # file_title读取文件名
    if local_file_path.endswith('.md'):
        # 处理md
        state['is_md_read_enabled'] = True
        state["md_path"] = local_file_path
    elif local_file_path.endswith('.pdf'):
        # 处理pdf
        state['is_pdf_read_enabled'] = True
        state["pdf_path"] = local_file_path
    else:
        logger.error(f"{function_name}文件格式不是md，pdf无法继续解析")
        raise TypeError("文件格式不是md，pdf无法继续解析")
    file_title = os.path.basename(local_file_path).split('.')[0]
    state['file_title'] = file_title
    # 结束节点输出
    logger.info(f">>>[{function_name}]开始结束了！现在的状态为 : {state}")
    add_done_task(state['task_id'],function_name)
    return state