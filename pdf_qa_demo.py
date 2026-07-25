"""
================================================================================
LangChain + ChromaDB PDF 问答 Demo
================================================================================

🎯 目标：跑通一个最简 RAG（检索增强生成）流程
📄 输入：PDF 文件（放在 ./pdfs/ 目录下）
💬 输出：基于 PDF 内容的交互式问答

核心流程（RAG 管线）：
  1. 加载 PDF  →  使用 PyPDFLoader 读取 PDF 文本
  2. 文本分割  →  用 RecursiveCharacterTextSplitter 切成小块
  3. 向量嵌入  →  用本地 HuggingFace 模型将文本转为向量（免费、离线）
  4. 存入向量库 →  存入 ChromaDB（本地持久化）
  5. 检索      →  根据用户问题，从向量库中找出最相关的文本块
  6. 生成答案  →  将检索结果作为上下文喂给 LLM，生成自然语言答案
  7. 交互问答  →  终端循环问答

每个步骤都有详细注释，帮助理解 RAG 的工作原理。

运行前准备：
  1. 复制 .env.example 为 .env，填入你的 API 配置
  2. 在 ./pdfs/ 目录下放入你的 PDF 文件
  3. pip install -r requirements.txt
  4. python pdf_qa_demo.py
"""

# ============================================================================
# 第零部分：编码设置（Windows 兼容性）
# Windows 中文环境默认使用 GBK 编码，emoji 和部分特殊字符会报错
# 这里强制将标准输出和标准错误流设置为 UTF-8
# ============================================================================
import sys
import io

# 检查是否为 Windows 平台，且 stdout 不支持 UTF-8 编码
# sys.stdout.encoding 通常是 'gbk' (中文 Windows)，需要重配置
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ============================================================================
# 第一部分：导入依赖
# 每个库的作用都有注释说明，帮助你理解 LangChain 生态的模块分工
# ============================================================================

import os
import glob

# --- 环境变量管理 ---
# python-dotenv：从 .env 文件加载配置（API Key 等敏感信息不应硬编码在代码里）
from dotenv import load_dotenv

# --- PDF 加载 ---
# PyPDFLoader：LangChain 社区提供的 PDF 文档加载器
# 底层使用 pypdf 库解析 PDF，将每一页转换为一个 Document 对象
from langchain_community.document_loaders import PyPDFLoader

# --- 文本分割 ---
# RecursiveCharacterTextSplitter：递归字符文本分割器
# 核心思路：按"段落 → 句子 → 单词 → 字符"的优先级逐级切割
# 尽量在自然边界（换行、句号）处断开，保持语义完整性
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 向量嵌入 ---
# HuggingFaceEmbeddings：使用 HuggingFace 开源模型在本地做文本向量化
# 默认使用 all-MiniLM-L6-v2：轻量、免费、离线的语义嵌入模型
# 向量维度 384，首次运行会自动下载约 90MB 模型文件，之后完全离线
from langchain_huggingface import HuggingFaceEmbeddings

# --- 向量数据库 ---
# Chroma：LangChain 对 ChromaDB 的封装
# ChromaDB 是一个开源的轻量级向量数据库，适合本地开发和原型验证
# 它会把向量数据持久化到本地磁盘（persist_directory）
from langchain_community.vectorstores import Chroma

# --- 大语言模型 ---
# ChatOpenAI：调用 OpenAI 兼容的聊天模型 API
# 支持任何兼容 OpenAI 接口的服务（通过 base_url 配置）
# 在这里用于根据检索到的文档内容生成自然语言答案
from langchain_openai import ChatOpenAI

# --- 提示词模板 ---
# ChatPromptTemplate：用于构建发送给 LLM 的提示词
# 支持占位符变量（如 {context}、{question}），运行时动态填充
from langchain_core.prompts import ChatPromptTemplate

# --- 输出解析 ---
# StrOutputParser：最简单的输出解析器，直接将 LLM 的响应转为纯字符串
from langchain_core.output_parsers import StrOutputParser


# ============================================================================
# 第二部分：环境变量加载与配置验证
# ============================================================================

def load_config():
    """
    加载 .env 文件中的配置，并验证必要项是否已填写。

    返回:
        dict: 包含 api_key, base_url, model_name, embedding_model_name 的字典

    如果缺少必要配置，会打印友好提示并退出程序。
    """
    # 加载 .env 文件（如果不存在则静默跳过，后续验证会报错）
    load_dotenv()

    # 从环境变量读取配置，os.getenv() 第二个参数是默认值
    config = {
        "api_key": os.getenv("API_KEY", ""),
        "base_url": os.getenv("BASE_URL", "https://api.openai.com/v1"),
        "model_name": os.getenv("MODEL_NAME", "gpt-3.5-turbo"),
    }

    # 验证 API Key 是否已配置（不能为空且不能是示例值）
    if not config["api_key"] or config["api_key"] == "sk-your-api-key-here":
        print("=" * 60)
        print("❌ 错误：API_KEY 未配置！")
        print("=" * 60)
        print("\n请按以下步骤配置：")
        print("  1. 复制 .env.example 为 .env")
        print("     Windows: copy .env.example .env")
        print("     Mac/Linux: cp .env.example .env")
        print("  2. 编辑 .env 文件，填入你的 API Key 和 Base URL")
        print("  3. 重新运行 python pdf_qa_demo.py")
        print("\n如果你没有 OpenAI 账号，可以使用任何兼容 OpenAI 接口的第三方服务。")
        sys.exit(1)

    print(f"✅ 配置加载成功")
    print(f"   API 地址: {config['base_url']}")
    print(f"   对话模型: {config['model_name']}")
    print(f"   嵌入模型: 本地 HuggingFace (all-MiniLM-L6-v2，免费离线)")
    print()

    return config


# ============================================================================
# 第三部分：PDF 文档加载
# ============================================================================

def load_pdfs(pdf_dir: str = "./pdfs"):
    """
    扫描指定目录下的所有 PDF 文件，逐个加载并合并。

    参数:
        pdf_dir: PDF 文件所在目录，默认为 ./pdfs

    返回:
        list[Document]: LangChain Document 对象列表
                       每个 Document 包含 page_content（文本）和 metadata（元数据）

    加载失败时打印错误并退出。
    """
    # 用 glob 扫描目录下所有 .pdf 文件
    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))

    # 如果没有找到 PDF 文件，给出友好提示
    if not pdf_files:
        print("=" * 60)
        print("❌ 错误：未找到 PDF 文件！")
        print("=" * 60)
        print(f"\n请将你的 PDF 文件放入 '{pdf_dir}' 目录下，然后重新运行。")
        print(f"当前扫描目录: {os.path.abspath(pdf_dir)}")
        sys.exit(1)

    print(f"📂 在 '{pdf_dir}' 目录下找到 {len(pdf_files)} 个 PDF 文件：")
    for f in pdf_files:
        print(f"   - {os.path.basename(f)}")
    print()

    # 逐个加载 PDF，将所有页面合并到一个列表中
    all_pages = []
    for pdf_path in pdf_files:
        try:
            # PyPDFLoader 会读取 PDF 的每一页
            # load() 返回一个 list，每个元素是一个 Document 对象（代表一页）
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            all_pages.extend(pages)
            print(f"   ✅ {os.path.basename(pdf_path)}: 加载了 {len(pages)} 页")
        except Exception as e:
            print(f"   ❌ {os.path.basename(pdf_path)}: 加载失败 - {e}")

    if not all_pages:
        print("\n所有 PDF 文件加载失败，程序退出。")
        sys.exit(1)

    print(f"\n📄 共加载 {len(all_pages)} 页文档\n")
    return all_pages


# ============================================================================
# 第四部分：文本分割
# ============================================================================

def split_documents(documents):
    """
    将长文档切分为较小的文本块（chunk）。

    为什么要切分？
    1. LLM 有上下文窗口限制（比如一次最多处理几千个 token）
    2. 太大的文本块会稀释语义，降低检索精度
    3. 小块文本更精准，检索时更容易命中相关内容

    RecursiveCharacterTextSplitter 的工作原理：
    - 它有一组分隔符优先级：["\\n\\n", "\\n", "。", ".", " ", ""]
    - 先尝试用最高优先级的分隔符（双换行 = 段落）切分
    - 如果某段还是太长，就用下一级分隔符继续切
    - 直到所有块都小于 chunk_size，或退到最低级（逐字符切分）

    chunk_overlap（重叠量）的作用：
    - 相邻两个 chunk 之间共享 200 个字符
    - 防止关键信息恰好落在两个 chunk 的边界上被"切断"
    - 比如一句话被切成两半，有了 overlap 就能在其中一个 chunk 里看到完整句子

    参数:
        documents: LangChain Document 列表

    返回:
        list[Document]: 切分后的 Document 列表
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,       # 每个文本块最多 1000 个字符
        chunk_overlap=200,     # 相邻块之间重叠 200 个字符
        # 以下两个参数用于计算 token 数（此处用字符数近似）
        # 精确计算需要 tiktoken 库，简单场景下字符数足够
        length_function=len,   # 用 len() 计算文本长度
        add_start_index=True,  # 在 metadata 中记录每个 chunk 在原文中的起始位置
    )

    # split_documents() 返回切分后的 Document 列表
    # metadata 中会自动添加原始文档信息（页码、来源文件等）
    splits = text_splitter.split_documents(documents)

    print(f"🔪 文本分割完成:")
    print(f"   原始文档: {len(documents)} 页")
    print(f"   分割后: {len(splits)} 个文本块")
    print(f"   每块最大: {text_splitter._chunk_size} 字符")
    print(f"   块间重叠: {text_splitter._chunk_overlap} 字符")
    print()

    return splits


# ============================================================================
# 第五部分：向量嵌入与 ChromaDB 存储
# ============================================================================

def create_vectorstore(splits, config):
    """
    将文本块转为向量并存入 ChromaDB。

    这一步是 RAG 的核心——让机器"理解"文本的语义：

    1. 嵌入模型（Embedding Model）将每个文本块转换为一串数字（向量）
       例如："苹果是一种水果" → [0.12, -0.34, 0.56, ...]

    2. 语义相似的文本，它们的向量在空间中距离很近
       例如："苹果好吃" 和 "香蕉很甜" 的向量距离 < "苹果好吃" 和 "电脑很快"

    3. 查询时，用户的问题也被转为向量，然后在向量空间中找最近的文本块

    ChromaDB 的作用：
    - 存储文本块 + 对应的向量 + 元数据
    - 提供高效的"近似最近邻"搜索（ANN）
    - 数据持久化到本地磁盘，下次运行可直接加载，无需重复向量化

    关于嵌入模型的选择：
    - 使用 HuggingFace 的 all-MiniLM-L6-v2（本地免费模型）
    - 优点：离线可用、零成本、速度够快（CPU 即可）
    - 向量维度：384（比 OpenAI 的 1536 维小，检索速度反而更快）
    - 首次运行会自动下载约 90MB 的模型文件到本地缓存
    - cachedir 参数可指定模型缓存目录（不设则用 HuggingFace 默认路径）

    参数:
        splits: 切分后的 Document 列表
        config: 配置字典（本函数中主要用于日志，不直接调用外部 API）

    返回:
        Chroma: ChromaDB 向量存储实例
    """
    # 创建本地 HuggingFace 嵌入模型实例
    # model_name: HuggingFace 上的模型标识
    #   - "all-MiniLM-L6-v2"：轻量通用模型，384 维，英文为主但也支持中文
    #   - 如需纯中文，可换成 "shibing624/text2vec-base-chinese"
    # model_kwargs: 传递给底层模型的参数
    #   - 'device': 'cpu' 使用 CPU 推理（无需 GPU）
    # encode_kwargs: 传递给 encode() 方法的参数
    #   - 'normalize_embeddings': True，对向量做归一化，提升余弦相似度计算精度
    print("🔄 正在加载本地 HuggingFace 嵌入模型...")
    print("   模型: all-MiniLM-L6-v2")
    print("   首次运行将下载约 90MB 模型文件，之后完全离线使用")
    print("   使用 CPU 推理，无需 GPU\n")

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )

    # 向量存储的本地持久化路径
    persist_dir = "./chroma_db"

    # 检查是否有已缓存的向量数据
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"📦 检测到已有向量数据 ({persist_dir})")
        print(f"   如果 PDF 文件有更新，请删除该目录后重新运行以重建索引。")
        print(f"   当前将直接加载已有数据，跳过向量化步骤。")
    else:
        print(f"⏳ 正在将 {len(splits)} 个文本块转为向量（本地 CPU 推理）...")
        print(f"   时间取决于文本量和 CPU 性能，一般几秒到几十秒...")

    # Chroma.from_documents() 做了三件事：
    # 1. 对每个 Document 调用 embeddings 生成向量
    # 2. 将所有（文本、向量、元数据）存入 ChromaDB
    # 3. 持久化到 persist_directory 指定的路径
    #
    # 如果 persist_directory 已有数据，会先加载已有数据，再追加新数据
    # （注意：重复运行会在已有数据上追加，可能导致数据重复）
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_dir,
    )

    print(f"✅ 向量存储就绪（路径: {os.path.abspath(persist_dir)}）")
    print(f"   集合中有 {vectorstore._collection.count()} 条记录")
    print()

    return vectorstore


# ============================================================================
# 第六部分：构建检索器
# ============================================================================

def create_retriever(vectorstore, k: int = 4):
    """
    从向量存储创建检索器。

    检索器的作用：
    - 接收用户问题（自然语言）
    - 将问题转为向量
    - 在 ChromaDB 中搜索最相似的 k 个文本块
    - 返回这些文本块的内容

    参数 k 的含义：
    - 每次检索返回最相关的 k 个文本块
    - k 太小 → 可能遗漏重要信息
    - k 太大 → 可能引入无关信息，干扰 LLM 判断
    - 一般 4-6 是经验值，根据文档内容和问题类型可调整

    参数:
        vectorstore: 向量存储实例
        k: 返回的文档块数量

    返回:
        VectorStoreRetriever: 检索器实例
    """
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k},  # search_kwargs 是传递给底层搜索函数的参数
    )
    print(f"🔍 检索器已创建（每次返回 top-{k} 个相关文本块）")
    print()
    return retriever


# ============================================================================
# 第七部分：构建 RAG 链
# ============================================================================

def build_rag_chain(config):
    """
    构建 RAG（检索增强生成）链——不含检索器。

    为什么把检索器从链里拆出来？
    这是为了修复之前版本的两个问题：
    1. 检索到的文档在链内部被"吞掉"了，外部拿不到，导致 'sources' 命令失效
    2. 没有对话历史，每次提问都是"失忆"的，记不住之前聊了什么

    新的数据流：
    用户问题
      │
      ├─→ ① 检索器.get_relevant_documents(question) → 相关文档（外部可见，存起来给 sources）
      │
      ├─→ ② 格式化文档 → context 字符串
      │
      └─→ ③ 格式化对话历史 → chat_history 字符串
      │
      ▼
    {"context": ..., "question": ..., "chat_history": ...}
      │
      ▼
    prompt.format() → LLM → StrOutputParser() → 答案

    参数:
        config: 配置字典

    返回:
        Runnable: 答案生成链（接收 {"context", "question", "chat_history"} 字典）
    """
    # --- 步骤 1：创建 LLM 实例 ---
    # temperature=0：让 LLM 的回答尽可能确定、事实性，减少"幻觉"
    llm = ChatOpenAI(
        openai_api_key=config["api_key"],
        openai_api_base=config["base_url"],
        model_name=config["model_name"],
        temperature=0,
    )

    # --- 步骤 2：定义提示词模板 ---
    # 新增 {chat_history} 占位符：让 LLM 知道之前聊了什么
    # 这样问"你刚才说了什么"时，LLM 可以从历史中回顾
    template = """你是一个专业的文档问答助手。请根据以下从文档中检索到的内容，结合对话历史，回答用户的问题。

要求：
- 只依据下面提供的【检索内容】来回答，不要使用你自己的知识
- 如果你无法从检索内容中找到答案，请直接说"根据提供的文档内容，无法回答这个问题"
- 回答要准确、简洁，尽量引用检索内容中的原文
- 如果用户的问题涉及之前的对话（如"刚才提到的那个..."），请参考【对话历史】来理解上下文

【对话历史】
{chat_history}

【检索内容】
{context}

【用户问题】
{question}

【回答】"""

    prompt = ChatPromptTemplate.from_template(template)

    # --- 步骤 3：用 LCEL 组装链 ---
    # 链结构简化了：不再内嵌 retriever，直接接收准备好的变量
    # prompt | llm | StrOutputParser 就是"拼提示词 → 调模型 → 出文本"三步
    chain = prompt | llm | StrOutputParser()

    print("🤖 RAG 链构建完成！")
    print(f"   提示词模板已加载（含对话历史支持）")
    print(f"   链结构: prompt + llm + output_parser")
    print()

    return chain


# ============================================================================
# 工具函数：格式化文档和对话历史
# ============================================================================

def format_docs(docs):
    """
    将检索到的 Document 列表格式化为带来源标注的上下文字符串。

    参数:
        docs: LangChain Document 对象列表

    返回:
        str: 格式化后的上下文字符串
    """
    if not docs:
        return "（未检索到相关文档内容）"

    formatted_parts = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "未知")
        source = doc.metadata.get("source", "未知文件")
        formatted_parts.append(
            f"[片段 {i} | 文件: {os.path.basename(source)} | 第 {page} 页]\n{doc.page_content}"
        )
    return "\n\n".join(formatted_parts)


def format_chat_history(history):
    """
    将对话历史列表格式化为字符串，供 LLM 理解上下文。

    对话历史是 [(question, answer), ...] 的列表，
    格式化为：
      用户: xxx
      助手: xxx
      用户: xxx
      助手: xxx

    只保留最近 5 轮对话，避免超出 LLM 上下文窗口。

    参数:
        history: list of (question, answer) tuples

    返回:
        str: 格式化后的对话历史字符串
    """
    if not history:
        return "（这是第一次对话，没有历史记录）"

    # 只取最近 5 轮，防止上下文过长
    recent = history[-5:]
    lines = []
    for q, a in recent:
        lines.append(f"用户: {q}")
        lines.append(f"助手: {a}")
    return "\n".join(lines)


# ============================================================================
# 第八部分：交互式问答循环
# ============================================================================

def interactive_qa(retriever, rag_chain):
    """
    终端交互式问答循环（带对话记忆）。

    每轮对话的完整流程：
    1. 用户输入问题
    2. 用检索器从 ChromaDB 中搜索最相关的文档片段 → 存入 last_sources（给 sources 命令用）
    3. 格式化检索结果 + 对话历史 + 用户问题 → 拼成完整的 prompt
    4. LLM 生成答案
    5. 将本轮问答追加到对话历史中
    6. 打印答案

    为什么把检索步骤从链里拆出来？
    - 可以在外部拿到检索结果 → sources 命令可以正常工作了
    - 可以在调用 LLM 之前打印/检查检索结果 → 方便调试

    对话记忆的作用：
    - 维护一个 chat_history 列表，记录每轮问答
    - 每次提问时，把最近的 5 轮对话历史传给 LLM
    - 这样 LLM 就能理解"刚才提到的那个..."这类指代

    参数:
        retriever: 检索器实例
        rag_chain: 答案生成链（不含检索器）

    输入 'quit'、'exit' 或 'q' 退出循环。
    输入 'sources' 查看上一轮检索到的文档来源。
    """
    print("=" * 60)
    print("📝 PDF 问答系统已就绪！")
    print("=" * 60)
    print()
    print("使用说明：")
    print("  - 输入你的问题，按回车提交")
    print("  - 系统会从 PDF 中检索相关内容，然后基于内容回答")
    print("  - 系统会记住对话上下文，可以追问或引用之前的回答")
    print("  - 输入 'sources' 查看上一个回答引用了哪些文档来源")
    print("  - 输入 'history' 查看当前对话历史")
    print("  - 输入 'quit' / 'exit' / 'q' 退出")
    print()

    # 对话历史：list of (question, answer) tuples
    # 每次问答后追加，传给 LLM 时只取最近 5 轮
    chat_history = []

    # 上一次检索到的文档列表，供 'sources' 命令查看
    last_sources = []

    while True:
        try:
            # 获取用户输入
            question = input("💬 你的问题: ").strip()

            # 空输入，跳过
            if not question:
                continue

            # 退出命令
            if question.lower() in ("quit", "exit", "q"):
                print("\n👋 再见！")
                break

            # 查看来源命令 —— 打印上一轮检索到的文档片段
            if question.lower() == "sources":
                if not last_sources:
                    print("还没有提问过，无法显示来源。\n")
                else:
                    print("\n📚 上一个回答引用的来源：")
                    for i, doc in enumerate(last_sources, 1):
                        page = doc.metadata.get("page", "未知")
                        source = doc.metadata.get("source", "未知")
                        preview = doc.page_content[:200].replace("\n", " ")
                        print(f"   [{i}] {os.path.basename(source)} - 第 {page} 页")
                        print(f"       内容预览: {preview}...\n")
                continue

            # 查看对话历史命令
            if question.lower() == "history":
                if not chat_history:
                    print("还没有对话历史。\n")
                else:
                    print("\n📝 对话历史：")
                    for i, (q, a) in enumerate(chat_history, 1):
                        print(f"   [{i}] 用户: {q}")
                        # 答案可能很长，只显示前 100 个字符
                        preview = a[:100].replace("\n", " ") + ("..." if len(a) > 100 else "")
                        print(f"       助手: {preview}")
                    print()
                continue

            # ================================================================
            # 核心流程：检索 → 格式化 → 生成答案 → 记录历史
            # ================================================================
            print("\n🤔 正在检索相关文档并生成答案...\n")

            # 步骤 1：检索 —— 从 ChromaDB 中找到最相关的 k 个文档片段
            # retriever.invoke(question) 返回 List[Document]
            docs = retriever.invoke(question)
            last_sources = docs  # 保存起来，供 sources 命令使用

            # 步骤 2：格式化 —— 将文档和对话历史转为 prompt 所需的字符串
            context = format_docs(docs)
            history_str = format_chat_history(chat_history)

            # 步骤 3：调用 LLM 生成答案
            # chain.invoke() 接收一个字典，键对应 prompt 模板中的占位符
            answer = rag_chain.invoke({
                "context": context,
                "question": question,
                "chat_history": history_str,
            })

            # 步骤 4：记录本轮问答到对话历史
            chat_history.append((question, answer))

            # 步骤 5：打印答案
            print("─" * 60)
            print(f"📖 回答：\n{answer}")
            print("─" * 60)
            print()
            print(f"💡 提示: 输入 'sources' 查看引用来源 | 'history' 查看对话历史 | 'quit' 退出")
            print()

        except KeyboardInterrupt:
            print("\n\n👋 检测到 Ctrl+C，退出。")
            break
        except Exception as e:
            print(f"\n❌ 出错了: {e}")
            print("请检查 API 配置和网络连接后重试。\n")


# ============================================================================
# 主函数：串联所有步骤
# ============================================================================

def main():
    """
    主函数：按顺序执行 RAG 管线的所有步骤。

    步骤概览：
      1. 加载配置（API Key、模型名等）
      2. 加载 PDF 文件
      3. 文本分割（长文档 → 小块）
      4. 向量嵌入 + 存入 ChromaDB
      5. 创建检索器
      6. 构建 RAG 链
      7. 启动交互式问答
    """
    print()
    print("=" * 60)
    print("🚀 LangChain + ChromaDB PDF 问答 Demo")
    print("=" * 60)
    print()

    # 步骤 1：加载配置
    config = load_config()

    # 步骤 2：加载 PDF
    pages = load_pdfs("./pdfs")

    # 步骤 3：文本分割
    splits = split_documents(pages)

    # 步骤 4：向量嵌入 + ChromaDB 存储
    vectorstore = create_vectorstore(splits, config)

    # 步骤 5：创建检索器
    retriever = create_retriever(vectorstore, k=4)

    # 步骤 6：构建 RAG 链（不含检索器，检索在交互循环中手动执行）
    rag_chain = build_rag_chain(config)

    # 步骤 7：启动交互式问答（传入检索器和答案生成链）
    interactive_qa(retriever, rag_chain)


# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    main()
