# LangChain + ChromaDB PDF 问答 Demo

一个极简的 RAG（检索增强生成）PDF 问答系统，用于学习 LangChain 和 ChromaDB 的核心概念。

## 架构

```
用户问题 → 向量检索 → 找到相关文档片段 → 连同问题发给 LLM → 生成答案
```

```
PDF 文档
  ↓  PyPDFLoader（加载）
原始文本
  ↓  RecursiveCharacterTextSplitter（切块）
文本块（chunks）
  ↓  HuggingFaceEmbeddings（向量化）
向量数据 → ChromaDB（持久化存储）
  ↑
用户问题 → 向量化 → 相似度搜索 → Top-K 相关片段 → 拼入 Prompt → LLM → 答案
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API

```bash
# Windows CMD / PowerShell:
copy .env.example .env
# 或 Git Bash:
cp .env.example .env
```

编辑 `.env`，填入你的 API 信息：

```env
API_KEY=你的密钥
BASE_URL=https://你的API地址/v1
MODEL_NAME=模型名称
```

支持任何兼容 OpenAI 接口的服务（SiliconFlow、DeepSeek、智谱等）。

### 3. 放入 PDF

将你要提问的 PDF 文件放入 `pdfs/` 目录。

### 4. 运行

```bash
python pdf_qa_demo.py
```

首次运行会自动下载 HuggingFace embedding 模型（约 90MB），之后完全离线。

## 技术栈

| 组件 | 用途 | 选型 |
|---|---|---|
| PDF 加载 | 读取 PDF 文本 | `PyPDFLoader` (pypdf) |
| 文本分割 | 长文本切块 | `RecursiveCharacterTextSplitter` |
| 向量嵌入 | 文本转向量 | `all-MiniLM-L6-v2` (HuggingFace, 本地免费) |
| 向量存储 | 持久化 + 相似搜索 | ChromaDB (本地磁盘) |
| 大模型 | 生成答案 | 通过 OpenAI 兼容 API 调用 (可配任意第三方) |
| 链式编排 | 串联检索+生成 | LangChain LCEL |

## 向量嵌入方案

本项目默认使用 **HuggingFace 本地模型**，不依赖外部 embedding API：

- 模型：`all-MiniLM-L6-v2`（384 维，轻量高效）
- 成本：完全免费，无需 API Key
- 性能：CPU 推理即可，几十页 PDF 几秒完成向量化
- 首次运行自动下载 ~90MB 模型文件，之后离线可用

如需切换模型，修改 `pdf_qa_demo.py` 中 `HuggingFaceEmbeddings` 的 `model_name` 参数。中文场景可考虑 `shibing624/text2vec-base-chinese`。

## 交互命令

```
💬 你的问题: 这篇文档主要讲了什么？
💬 你的问题: sources       ← 查看上一个回答引用了哪些文档片段
💬 你的问题: quit           ← 退出
```

## 项目结构

```
lanchain_demo/
├── pdf_qa_demo.py        # 主程序，含详尽中文注释
├── requirements.txt      # Python 依赖
├── .env.example          # 配置模板
├── pdfs/                 # 放 PDF 文件的目录
│   └── .gitkeep
├── chroma_db/            # 向量数据（自动生成，可删除重建）
└── README.md
```

## 常见问题

**Q: 换了一批 PDF，怎么重建索引？**

删除 `chroma_db/` 目录后重新运行即可。

**Q: 回答质量不好怎么办？**

可以尝试调整 `chunk_size`（默认 1000）和 `chunk_overlap`（默认 200）参数，位于 `pdf_qa_demo.py` 的 `split_documents()` 函数中。

**Q: 想用 API 做 embedding 而不是本地模型？**

将 `create_vectorstore()` 中的 `HuggingFaceEmbeddings` 换回 `OpenAIEmbeddings`，并在 `.env` 中配置 `EMBEDDING_MODEL_NAME` 即可。
