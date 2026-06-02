import json
import os
import re
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task, add_done_task

DEFAULT_MAX_CONTENT_LENGTH = 512
MIN_CONTENT_LENGTH = 256
def step_1_get_content(state):
    md_content = state['md_content']
    if not md_content:
        logger.error(f"{step_1_get_content}没有有效的md内容，直接抛出异常")
        raise Exception("请检查输入文件路径是否正确")
    md_content = md_content.replace('\r\n','\n').replace('\r','\n')
    file_title = state.get('file_title','default_file')
    return md_content,file_title


def step_2_split_by_title(md_content, file_title):
    """
    语义切割根据标题切割
    :param md_content:
    :param file_title:
    :return: sections = [{content:每个标题下的内容,title:标题,file_title:文件名}]
    """
    title_pattern = r'^\s*#{1,6}\s+.+'
    lines = md_content.split('\n')
    current_title = ""
    current_lines = []
    title_count = 0
    is_code_block = False
    # 最终存储的列表sections
    sections = []
    # 循环每行的列表
    for line in lines:
        strip_line = line.strip()
        # 判断是不是代码块
        if strip_line.startswith('```') or strip_line.startswith('~~~'):
            is_code_block = not is_code_block
            # 一定不是标题
            current_lines.append(line)
            continue
        is_title = (not is_code_block) and re.match(title_pattern,strip_line)

        if is_title:
            # 先检查是不是第一次碰到标题
            if current_lines:
                sections.append({
                    "title":current_title,
                    "content":'\n'.join(current_lines),
                    'file_title':file_title
                })
            #     是标题的处理方法
            current_title = strip_line
            current_lines = [line]
            title_count += 1
        else:
            current_lines.append(line)
    if current_lines:
        sections.append({
            "title": current_title,
            "content": '\n'.join(current_lines),
            'file_title': file_title
        })

    logger.info(f"已经完成了chunks的粗切!识别chunk数量{title_count},切片内容{sections}")
    return sections,title_count,len(lines)


def split_long_section(section, max_length):
    # 将当前chunk进行二次切割(如果内容超长)
    content = section['content']
    if len(content) <= max_length:
        logger.info(f"{content}当前长度小于{max_length}")
        return [section]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_length,
        chunk_overlap= 100,
        separators=['\n\n','\n','。',"！","：",' ']
    )
    sub_sections = []
    for index,chunk in enumerate(splitter.split_text(content),start=1):
        text = chunk.strip()
        title = f"{section['title']}_{index}"
        parent_title = section.get('title')
        file_title = section.get('file_title')
        part = index
        sub_sections.append({
            "title":title,
            "content":text,
            'file_title':file_title,
            "parent_title":parent_title,
            "part":part,
        })

    logger.info(f"文档粗切完成结果为{sub_sections}")
    return sub_sections


def merge_short_sections(final_sections, min_length):
    """
    上一次切得太碎还要合并
    必须是同一个parent_title才能合并
    :param final_sections:
    :param min_length:
    :return:
    """
    merge_sections = []
    pre_section = None
    for section in final_sections:
        if pre_section is None:
            pre_section = section
            continue
        #判断是不是短块
        is_short_content =  len(pre_section.get('content')) < min_length
        #判断是不是同一个标题下的数据
        is_same_parent_title = pre_section.get('parent_title') == section.get('parent_title') and (pre_section.get('parent_title') != None or section.get('parent_title') != None)
        if is_short_content and is_same_parent_title:
            #上一次是短块又和这一次是同一个标题
            current_content = section.get('content')
            pre_section['content'] +="\n\n"+ current_content
            pre_section['part'] = section.get('part')
        else:
            merge_sections.append(pre_section)
            pre_section = section
    if pre_section is not None:
        merge_sections.append(pre_section)
    return merge_sections



def step_3_refine_chunks(sections, max_length, min_length):
    """
    超过DEFAULT_MAX_CONTENT_LENGTH进行切割
    小于MIN_CONTENT_LENGTH进行根据parent_title进行合并
    :param sections: 
    :param DEFAULT_MAX_CONTENT_LENGTH: 
    :param MIN_CONTENT_LENGTH: 
    :return: 
    """
    final_sections = []#存储处理后的块
    # 超过的先切碎
    for section in sections:
        sub_sections = split_long_section(section,max_length)
        final_sections.extend(sub_sections)
    #小于的在合并
    final_sections = merge_short_sections(final_sections,min_length)
    for section in final_sections:
        section['part'] = section.get('part') or 1
        section['parent_title'] = section.get('parent_title') or section.get('title')


    logger.info(f"文档切割完成切割结果{final_sections}")
    return final_sections


def step_4_backup_chunks(state, sections):
    """
    将切割完的碎片进行存储
    :param state:
    :param sections:
    :return:
    """
    local_dir = state.get('local_dir')
    backup_file_path = os.path.join(local_dir,"chunks.json")
    with open(backup_file_path,'w',encoding='utf-8') as f:
        json.dump(
            sections,
            f,
            ensure_ascii=False,
            indent=4,
        )
    logger.info(f"已经将内容进行备份到本地{backup_file_path}")


def node_document_split(state: ImportGraphState):
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'], function_name)
    try:
        # 1.参数校验(md_content)
        md_content,file_title = step_1_get_content(state)
        # 2.粗切割->使用标题切割[{content:每个标题下的内容,title:标题,file_title:文件名}]
        sections,title_count,lines_count = step_2_split_by_title(md_content,file_title)
        if title_count == 0:
            sections = [{"title":"没有标题","content":md_content,"file_title":file_title}]
        # 3.进行细切割根据文本块大小进行切割和合并
        sections = step_3_refine_chunks(sections,DEFAULT_MAX_CONTENT_LENGTH,MIN_CONTENT_LENGTH)
        state['chunks'] = sections
        # 4.对当前的chunks进行本地化保存
        step_4_backup_chunks(state,sections)

    except Exception as e:
        logger.error(f"发生异常{e}")
        raise
    finally:
        logger.info(f">>>[{function_name}]结束执行了！现在的状态为 : {state}")
        add_done_task(state['task_id'], function_name)
    return state


if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    from app.import_process.agent.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir":os.path.join(PROJECT_ROOT, "output"),
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(result_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")