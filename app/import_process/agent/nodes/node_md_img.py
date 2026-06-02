import os
import re
import sys
import base64
from collections import deque
from pathlib import Path
from typing import Tuple

from minio.deleteobjects import DeleteObject

from app.clients.minio_utils import get_minio_client
from app.conf.lm_config import lm_config
from app.conf.minio_config import minio_config
from app.conf.utils.rate_limit_utils import apply_api_rate_limit
from app.utils.task_utils import add_done_task, add_running_task
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.lm.lm_utils import get_llm_client

"""
主要目的是将md文件里面的图片进行单独处理，方便后面使用模型识别图片的含义
图片->文件服务器->图片网络地址  (上下文)图片->视觉模型->图片总结
->【图片总结】(网络图片地址)->state -> md_content == 新的内容 || md_path = 处理后的md地址  
"""

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
def is_supported_image(filename: str) -> bool:

    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


def step_1_get_content(state:ImportGraphState):
    # 1.获取md地址
    md_file_path = state['md_path']
    if not md_file_path:
        raise ValueError("md_path不能为null")
    md_path_obj = Path(md_file_path)
    if not md_path_obj.exists():
        raise FileNotFoundError(f"md_path{md_file_path}文件不存在")
    if not state['md_content']:
#         有就说明在pdf解析过来没有就是 本来就是md文件
        with open(md_file_path,"r",encoding="utf-8") as f:
            md_content = f.read()
        state['md_content'] = md_content
    images_dir_obj = md_path_obj.parent / 'images'
    return state['md_content'],md_path_obj,images_dir_obj


def find_image_in_md_content(md_content, image_file ,context_length:int=100):
    """
    从md_content中提取图片上下文(100)
    :param md_content:
    :param image_file:
    :return:
    """
    # 定义正则表达式
    pattern = re.compile(r"!\[.*?\]\(.*?"+image_file+r".*?\)")
    content = None
    items = list(pattern.finditer(md_content))
    if not items:
        return None
    if item :=items[0]:
        start,end = item.span()#span是获取正则表达式匹配对象的起始和终止位置
        pre_text = md_content[max(start-context_length,0):start]
        post_text = md_content[end:min(end+context_length,len(md_content))]
        content = (pre_text,post_text)
    if content:
        logger.info(f"当前图片{image_file}在{md_content[:100]}中,截取到第一个上下文{content}")
        return content
    return None


def step_2_scan_images(md_content, images_dir_obj)->list[Tuple[str,str,Tuple[str,str]]]:
    """

    :param md_content:
    :param images_dir_obj:
    :return: [图片名称，图片地址，（上文，下文）]
    """
#     进行md中图片识别。并且截取图片对应的上下文
    targets = []
    for image_file in os.listdir(images_dir_obj):
        if not is_supported_image(image_file):
            logger.warning(f"当前文件{image_file}不是图片格式无需处理")
            continue
#         在md中查询，是否存在该图片，存在的话就截取上下文
        content_data = find_image_in_md_content(md_content,image_file)
        if not content_data:
            logger.warning(f"图片{image_file}在md文件中未找到，上下文为空")
            continue
        targets.append((image_file,str(images_dir_obj/image_file),content_data))

    return targets


def step_3_generate_img_summaries(targets, stem):
    """
    获取图片的内容描述根据视觉模型
    :param targets: list[Tuple[str,str,Tuple[str,str]]](图片名，图片地址，（上文，下文）)
    :param stem: 保存图片的文件夹名字
    :return: {图片名:总结和描述}
    """
    summaries = {}
    request_time = deque()
    for image_file,image_path,context in targets:
        # 1.访问限速
        apply_api_rate_limit(request_times=request_time,max_requests=3000)
        # 2.向视觉模型发起请求
        vm_model = get_llm_client(model=lm_config.lv_model)
        prompt = load_prompt("image_summary",root_folder=stem,image_content=context)

        with open(image_path,"rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")#字节转字符
        messages = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"image_url",
                        "image_url":{
                            "url":f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {"type":"text","text":f"{prompt}"}
                ]
            }
        ]
        response = vm_model.invoke(messages)
        summary = response.content.strip().replace("\n","")
        summaries[image_file] = summary
    logger.info(f"总结图片,获取结果{summaries}")
    return summaries


def step_4_upload_images_and_replace_md(summaries, targets, md_content, stem):
    """
    将图片传递到minio服务器
    将md图片地址替换成minio的地址
    替换图片描述
    :param summaries: 图片名，描述
    :param targets: 图片名，原地址，(上文，下文)
    :param md_content: 原md文件内容
    :param stem: md文件名
    :return: 新md文件内容
    """
    # 1.删除minio中冗余的数据
    minio_client = get_minio_client()
    object_list = minio_client.list_objects(minio_config.bucket_name,
                              prefix=f"{minio_config.minio_img_dir[1:]}/{stem}",
                              recursive=True)
    delect_object_list = [DeleteObject(obj.object_name) for obj in object_list]
    minio_client.remove_objects(minio_config.bucket_name,delect_object_list)
    logger.info(f"已经完成{stem}文件夹下的对象清空，本次删除了{len(delect_object_list)}个对象!!")
    # 2.上传图片文件到minio
    # 图片名:图片地址(url)
    images_url = {}
    for image_file,image_path, _ in targets:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=f"{minio_config.minio_img_dir}/{stem}/{image_file}",
                file_path=image_path,
                content_type="image/jpeg",
            )
            images_url[image_file] = f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_file}"
            logger.info(f"完成图片{image_file}上传，上传图片地址为{images_url[image_file]}")
        except Exception as e:
            logger.error(f"上传图片失败{image_file}，失败原因{e}")

    # 3.md图片地址替换，描述替换
    # image_info为{图片名,(图片描述，图片地址)}
    image_infos={}
    logger.info(f"=========={summaries}")
    for image_file,summary in summaries.items():
        if url:=images_url.get(image_file):
            image_infos[image_file] = (summary,url)
    logger.info(f"图片处理的汇总结果{image_infos}")

    if image_infos:
        for image_file,(summary,url) in image_infos.items():
            rep = re.compile(r"!\[.*?\]\(.*?" + image_file + r".*?\)")
            md_content = rep.sub(f"![{summary}]({url})",md_content)

    logger.info(f"已经完成了md内容的替换新的内容为{md_content}")
    return md_content


def step_5_replace_md_and_save(new_md_content, md_path_obj)->str:
    """
    完成新md的替换
    :param new_md_content: 新内容
    :param md_path_obj: 老地址
    :return: 新地址
    """
    new_md_path_str = os.path.splitext(md_path_obj)[0] + "_new.md"
    with open(new_md_path_str,"w",encoding="utf-8") as f:
        f.write(new_md_content)
    logger.info(f"完成新地址的写入，新的地址为{new_md_path_str}")
    return new_md_path_str

def node_md_img(state: ImportGraphState)->ImportGraphState:
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'], function_name)

    # 1.校验并获取本次操作的数据
    md_content,md_path_obj,images_dir_obj = step_1_get_content(state)

    if not images_dir_obj.exists():
        logger.info(f">>>[{function_name}]没有图片！直接返回 : {state}")
        add_done_task(state['task_id'], function_name)
        return state

    # 2.识别md中使用过的图片，采取下一步操作
    targets = step_2_scan_images(md_content,images_dir_obj)
    # 3.根据视觉模型总结图片信息
    summaries = step_3_generate_img_summaries(targets,images_dir_obj.stem)

    # 4.上传图片到minio以及更新md图片地址
    new_md_content = step_4_upload_images_and_replace_md(summaries,targets,md_content,md_path_obj.stem)
    # 5.把新md内容替换到旧的md文件里面
    new_md_file_path = step_5_replace_md_and_save(new_md_content,md_path_obj)
    state['md_content'] = new_md_content
    state['md_path']= new_md_file_path

    logger.info(f">>>[{function_name}]结束执行了！现在的状态为 : {state}")
    add_done_task(state['task_id'], function_name)
    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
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
        print(test_md_path)
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")