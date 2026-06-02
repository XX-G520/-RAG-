# 智能文档处理问答系统

> **把产品 PDF 手册变成"能聊天"的智能知识库**

---

## 这项目是干嘛的？

简单说：**上传产品说明书（PDF 格式），就能直接用自然语言问它问题。**

比如：
- 你把 "华为 MateBook 用户手册.pdf" 传上去
- 然后可以直接问：**"这款笔记本有几个 USB 接口？"**
- 系统会自动从手册里找到答案回答你

---

## 核心功能

| 功能 | 说明 |
|------|------|
| 📤 **上传文档** | 支持 PDF 文件，自动解析成可处理的文字 |
| 🧠 **智能问答** | 基于文档内容回答你的问题，不乱编 |
| 🖼️ **图片回答** | 如果答案需要看图（比如接线图），会把图片一起展示 |
| 🔍 **联网搜索** | 知识库里没有的，会自动上网帮你查 |
| 💬 **对话历史** | 记住上下文，可以连续追问 |
| 📱 **可视化界面** | 提供网页版聊天界面，开箱即用 |

---

## 它是怎么工作的？

整个过程分为 **"喂知识"** 和 **"问问题"** 两大步：

### 第一步：喂知识（导入流程）

```
你上传 PDF
    ↓
PDF 解析 → 变成文字(Markdown)
    ↓
图片提取 → 上传到 MinIO 图片服务器，打上文字描述
    ↓
文档切分 → 按章节切成小段（比如"第一章"是一段）
    ↓
商品识别 → AI 认出这篇文章讲的是什么产品
    ↓
向量化 → BGE-M3 模型把每段文字变成"数学向量"
    ↓
存入向量库 → 写入 Milvus（专门的向量数据库）
```

**打个比方**：就像你在看书之前，先把书拆成一页一页的，给每页贴上标签，然后按顺序放进文件柜里。

### 第二步：问问题（查询流程）

```
你提问："这个产品功率多大？"
    ↓
问题理解 → AI 分析你问的是哪个产品，改写问题
    ↓
三路搜索（并行）：
   ├─ 向量搜索 → 在知识库里找相关段落
   ├─ HyDE 搜索 → 先生成假设答案再搜索（更准）
   └─ 联网搜索 → 从互联网找答案
    ↓
结果合并 → RRF 算法把三路结果合并排序
    ↓
重排序 → 用 BGE-Reranker 模型精排，选最相关的 Top-K
    ↓
生成答案 → 大语言模型根据找到的资料组织语言回答
```

**打个比方**：就像你去图书馆查资料，先查目录找相关书籍、再问朋友有没有推荐、同时上网搜一下，最后综合所有信息给你一个最靠谱的回答。

---

## 技术架构

```
┌──────────────────────────────────────────┐
│              前端页面 (HTML)               │
│        文件上传页  ←→  聊天问答页           │
└────────────────┬─────────────────────────┘
                 │
┌────────────────▼─────────────────────────┐
│           FastAPI 后端服务                 │
│    端口 8000(导入服务)  端口 8001(问答服务) │
└───────┬────────────────────┬──────────────┘
        │                    │
┌───────▼──────┐    ┌───────▼──────────────┐
│  导入工作流   │    │   查询工作流           │
│  (LangGraph) │    │  (LangGraph)          │
│  7个节点串联  │    │  7个节点(含并行)       │
└───────┬──────┘    └───────┬──────────────┘
        │                    │
┌───────▼────────────────────▼──────────────┐
│             外部服务 & 数据库               │
│                                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │  Milvus  │  │  MinIO   │  │ MongoDB  │  │
│  │ 向量数据库│  │ 图片存储  │  │ 对话历史  │  │
│  └──────────┘  └──────────┘  └──────────┘  │
│                                            │
│  ┌──────────┐  ┌──────────────────────┐   │
│  │ BGE-M3   │  │ 大语言模型 (千问/...) │   │
│  │ 向量模型  │  │ 文本生成 + 视觉理解   │   │
│  └──────────┘  └──────────────────────┘   │
└────────────────────────────────────────────┘
```

### 用到了什么技术？

| 技术 | 用来干嘛 |
|------|----------|
| **FastAPI** | Python 写的后端 Web 服务，提供 HTTP 接口 |
| **LangGraph** | 工作流编排工具，像搭积木一样串联各个处理步骤 |
| **Milvus** | 向量数据库，存文字的"数学向量"，用于相似度搜索 |
| **MinIO** | 对象存储，存图片文件，兼容 AWS S3 协议 |
| **MongoDB** | 存用户和 AI 的聊天对话记录 |
| **BGE-M3** | 文本向量化模型，把文字变成电脑能理解的"向量" |
| **BGE-Reranker** | 重排序模型，给搜索结果重新打分排序 |
| **MinerU** | PDF 解析服务，把 PDF 转成 Markdown 格式 |
| **大语言模型** | 阿里云百炼千问（或其他 OpenAI 兼容的模型） |

---

## 快速启动

### 1. 环境要求

- Python 3.12+
- 需要启动：Milvus、MinIO、MongoDB 三个外部服务

### 2. 配置环境变量

复制 `.env` 文件，填写以下关键配置：

```bash
# MinIO 配置（图片存储）
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=your_access_key
MINIO_SECRET_KEY=your_secret_key
MINIO_BUCKET_NAME=rag-images
MINIO_IMG_DIR=/images

# Milvus 配置（向量数据库）
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=rag_chunks
ITEM_NAME_COLLECTION=item_names

# MongoDB 配置（对话历史）
MONGO_URI=mongodb://localhost:27017
MONGO_DATABASE=rag_chat

# 大模型 API 配置（阿里云百炼）
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=sk-your-api-key
LLM_DEFAULT_MODEL=qwen-max
VL_MODEL=qwen-vl-max

# MinerU PDF 解析服务
MINERU_BASE_URL=https://mineru.net/api/v4
MINERU_API_TOKEN=your-token

# BGE 模型路径（需要先下载到本地）
BGE_M3_PATH=D:/ai_models/bge-m3
BGE_RERANKER_LARGE_PATH=D:/ai_models/bge-reranker-large
```

### 3. 下载 AI 模型

```bash
# 下载 BGE-M3 向量模型
python app/tool/download_bgem3.py

# 下载 BGE-Reranker 重排序模型
python app/tool/download_reranker.py
```

### 4. 启动服务

```bash
# 启动导入服务（端口 8000）
python app/import_process/api/import_service.py

# 启动问答服务（端口 8001）
python app/query_process/api/query_server.py
```

### 5. 访问页面

- **文件上传页**：http://localhost:8000/import
- **聊天问答页**：http://localhost:8001/chat

---

## 项目目录结构（快速了解）

```
dataset_rag/
├── app/                          # 核心代码
│   ├── import_process/           # 文档导入功能
│   │   ├── agent/nodes/          # 导入流程的各个处理节点
│   │   ├── api/import_service.py # 导入接口服务
│   │   └── page/import.html      # 上传页面
│   ├── query_process/            # 问答查询功能
│   │   ├── agent/nodes/          # 问答流程的各个处理节点
│   │   ├── api/query_server.py   # 问答接口服务
│   │   └── page/chat.html        # 聊天页面
│   ├── clients/                  # 外部服务连接（Milvus/MinIO/MongoDB/Neo4j）
│   ├── conf/                     # 各种配置文件
│   ├── core/                     # 核心工具（日志、提示词加载）
│   ├── lm/                       # AI 模型（大模型、向量模型、重排序模型）
│   └── utils/                    # 通用工具函数
├── doc/                          # 示例文档（PDF 产品手册）
├── prompts/                      # AI 提示词模板
├── output/                       # 处理后的输出文件
└── logs/                         # 运行日志
```

---

## 常见问题

**Q: 只能上传 PDF 吗？**
A: 目前主要支持 PDF，也支持直接上传 Markdown(.md) 文件。

**Q: 文档导入后存在哪里了？**
A: 文字内容会变成"向量"存在 Milvus 里，图片存在 MinIO 里，对话记录存在 MongoDB 里。

**Q: 必须联网吗？**
A: 知识库问答在本地就能完成。联网搜索需要连接阿里云百炼服务。

**Q: 支持多少个文档？**
A: 没有数量限制，取决于你的 Milvus 和 MinIO 的存储容量。

**Q: 能识别图片内容吗？**
A: 可以。上传 PDF 中的图片会被提取，由视觉 AI 模型（qwen-vl）自动生成文字描述。
