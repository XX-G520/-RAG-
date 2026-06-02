import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

from app.conf.mineru_config import mineru_config
from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.path_util import PROJECT_ROOT


# 做路径校验
def step_1_validate_paths(state):
    logger.debug(f">>>[在pdf转md下，开始进行文件格式校验!!!]")
    pdf_path = state['pdf_path']
    local_dir = state['local_dir']
    if not pdf_path:
        logger.error("step_1_validate_paths检查发现没有输入文件，无法继续解析")
        raise ValueError("step_1_validate_paths检查发现没有输入文件，无法继续解析")
    if not local_dir:
        local_dir = PROJECT_ROOT /"output"
        logger.info("step_1_validate_paths检查发现local_dir没有赋值给他赋默认值")
    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)
    if not pdf_path_obj.exists():
        logger.error("step_1_validate_paths检查发现pdf_path文件不存在，请检查输入路径是否正确")
        raise ValueError("step_1_validate_paths检查发现pdf_path文件不存在，请检查输入路径是否正确析")
    if not local_dir_obj.exists():
        logger.error("step_1_validate_paths检查发现local_dir文件不存在，主动创建文件夹!!!!")
        local_dir_obj.mkdir(parents=True,exist_ok=True)

    return pdf_path_obj,local_dir_obj

def step_2_upload_and_poll(pdf_path_obj)->str:
    #     传入的是上传解析文件的地址
    # 输出的是pdf转换成的zip文件地址
    url = f"{mineru_config.base_url}/file-urls/batch"
    token = mineru_config.api_key
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {token}'
    }
    data = {
        "files":[
            {"name":pdf_path_obj.name}
        ],
        "model_version":"vlm"
    }
    response = requests.post(url,headers=headers,json=data)
    if response.status_code != 200 or response.json()['code'] != 0:
        logger.error(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
        raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
    upload_url = response.json()['data']["file_urls"][0]
    batch_id = response.json()['data']["batch_id"]

    #     使用put请求将文件传送到upload_url地址
    try:
        http_session = requests.Session()
        http_session.trust_env = False  # 禁止走代理
        with open(pdf_path_obj, 'rb') as f:
            file_data = f.read()
        upload_response = http_session.put(upload_url, file_data)
        if upload_response.status_code != 200:
            logger.error(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
            raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
    except Exception as e:
        logger.error(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
        raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确")
    finally:
        http_session.close()

    #     获取请求结果
    url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    start_time = time.time()
    timeout_seconds = 600
    poll_interval = 3
    while True:
        if time.time() - start_time > timeout_seconds:
            logger.error(f"[step_2_upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确")
            raise TimeoutError(f"[step_2_upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确")

        res = requests.get(url,headers=headers)
        if res.status_code != 200:
            if 500 <= res.status_code < 600:
                time.sleep(poll_interval)
                continue
            else:
                raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，返回的状态码为{res.status_code}")
        json_data = res.json()
        if json_data['code'] != 0:
            raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，返回的错误{json_data['code']}信息:{json_data['msg']}")
        extract_result = json_data['data']['extract_result'][0]
        if extract_result['state'] == 'done':
            #解析完毕可以获取结果
            zip_url = extract_result['full_zip_url']
            logger.info(f"已经完成pdf解析，耗时{time.time()-start_time},解析结果为{zip_url}")
            return zip_url
        else:
            time.sleep(poll_interval)

def step_3_download_and_extract(zip_url, local_dir_obj, stem)->str:
    """

    :param zip_url: 下载md.zip的URL地址
    :param local_dir_obj:  下载存储的文件夹地址
    :param stem:  原文件的文件名
    :return: 返回的md在本地的地址
    """
    # 1.下载zip文件 response响应体
    response = requests.get(zip_url)
    if response.status_code != 200:
        logger.error(f"[step_3_download_and_extract]下载文件失败，请检查输入文件路径是否正确")
        raise TimeoutError(f"[step_3_download_and_extract]下载文件失败，请检查输入文件路径是否正确")
    # 2.将响应体的zip文件保存到本地
    zip_save_path = local_dir_obj / f"{stem}_result.zip"
    with open(zip_save_path,'wb') as f:
        f.write(response.content)
    logger.info(f"[step_3_download_and_extract]下载文件成功，下载文件位置{zip_save_path}")
    # 3.清空旧目录
    extract_target_dir = local_dir_obj / stem
    if extract_target_dir.exists():
        # 递归删除extract_target_dir内容和文件夹本身
        shutil.rmtree(extract_target_dir)
    extract_target_dir.mkdir(parents=True,exist_ok=True)
    # 4.进行zip文件解压
    with zipfile.ZipFile(zip_save_path,'r') as zip_file_object:
        zip_file_object.extractall(extract_target_dir)
    # 5.返回md保存地址
    md_file_list = list(extract_target_dir.rglob('*.md'))
    target_md_file = None#存储最终的md文件
    #     检查有没有原文件名.md
    for md_file in md_file_list:
        if md_file.name == stem+".md":
            target_md_file = md_file
            break
    #   检查有没有full.md
    if not target_md_file:
        for md_file in md_file_list:
            if md_file.name.lower() == "full.md":
                target_md_file = md_file
                break
    #   检查有没有其他.md
    if not target_md_file:
        target_md_file = md_file_list[0]

    # 对文件夹改名统一叫做原文件名.md
    if target_md_file.stem != stem:
        # with_name是修改Path对象的文件名
        # rename 是修改磁盘中的文件名称 返回值是新路径的Path对象
        target_md_file = target_md_file.rename(target_md_file.with_name(f"{stem}.md"))

    final_md_file = str(target_md_file.resolve())
    logger.info(f"[step_3_download_and_extract]完成md的解压，最终存储路径{final_md_file}")
    return final_md_file

def node_pdf_to_md(state: ImportGraphState):
    """
    1.日志输出
    2.参数校验（local_dir/local_file_path）完成校验
    3.将pdf文件上传给minerU进行解析(local_file_path)返回一个下载文件的地址XX.zip url地址
    4.下载zip包并进行解析和提取(local_dir)
    5.把md_path地址进行赋值，读取md文件内容赋值到md_context
    6.结束的日志和任务状态的配置
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>>[{function_name}]开始执行了！现在的状态为 : {state}")
    add_running_task(state['task_id'],function_name)
    try:
        # 参数校验（local_dir/pdf_path）完成校验
        # 返回校验完毕，可以直接使用路径对象
        pdf_path_obj,local_dir_obj = step_1_validate_paths(state)
    #     将pdf文件上传给minerU进行解析(local_file_path)返回一个下载文件的地址XX.zip url地址
        zip_url = step_2_upload_and_poll(pdf_path_obj)
        # 下载zip包并进行解析和提取(local_dir)
        md_path = step_3_download_and_extract(zip_url,local_dir_obj,pdf_path_obj.stem)
        state['md_path'] = md_path
        state['local_dir'] = str(local_dir_obj)
    #     读取md内容赋值给md_context
        with open(md_path,'r',encoding='utf-8') as f:
            state['md_content'] = f.read()
    except Exception as e:
        #处理异常
        logger.error(f">>>[{function_name}]使用minerU解析发生了异常！异常信息{e}")
        raise
    finally:
        logger.info(f">>>[{function_name}]开始结束了！现在的状态为 : {state}")
        add_done_task(state['task_id'], function_name)

    return state
if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output")
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")