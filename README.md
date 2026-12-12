# 源鉴 RepoNoesis

> 2026 年下半年，AI 迭代得太快，源鉴被 Codex 一脚踹死，现已**停止维护**。
>
> 这段讣告也是 Codex 写的。

源鉴是一个在本地运行的代码阅读工具，适合用来读中小型 Python Git 仓库。你可以在 Windows 上通过浏览器或独立桌面窗口使用它。

做源鉴的初衷很简单。读一个陌生项目时，明明只想弄懂一个函数，却要先在编辑器里翻文件、找定义、复制代码。把代码贴进聊天框，聊到一半又发现少贴了一个函数。

在源鉴里，导入一次仓库就可以直接提问。需要更多上下文时，Agent 可以自己接着查。想核对回答中的某句话，点一下旁边的引用，就能打开对应版本的文件，跳到那几行代码。

## 从哪里开始读

以 Python 命令行框架 [Click](https://github.com/pallets/click) 为例，手头有文件名、报错信息，或者只知道自己想问什么，都有相应的入口。

| 入口 | 操作示例 | 结果 |
| --- | --- | --- |
| 项目地图 | 搜索 `shell_completion.py` | 文件在仓库中的位置和源码全文 |
| 源码问答 | 开启路径解析后，`Path.convert` 检查读写和执行权限时分别用哪条路径？ | 两处判断的区别，以及对应的文件和行号 |
| 源码探索 → 报错定位 | 粘贴 `nargs=-1 is not supported for options.` | 可能抛出这条错误的函数、语句和外层判断条件 |
| 源码探索 → 用例对照 | 搜索 `split_arg_string`，比较普通空格与转义空格 | 两组输入、作者预期的拆分结果、原始断言和候选实现 |

**只想看代码、查报错或比用例，可以先不填生成 API 密钥。** 首次导入仍需准备本地 BGE-M3 模型。源鉴通过静态分析读取仓库，无需安装被分析项目的依赖，也不会运行它的代码或测试。

## 快速开始

### 网页版

#### 1. 安装依赖

准备好 Git、Python 3.12 和 Node.js（含 npm，已在 Node.js 24 上验证）。在 Windows PowerShell 中执行以下命令。

```powershell
git clone https://github.com/anon-0215/RepoNoesis.git
Set-Location RepoNoesis
python -m venv .venv
$env:REPONOESIS_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
& $env:REPONOESIS_PYTHON -m pip install -r backend/requirements.txt
npm --prefix frontend ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

#### 2. 准备模型和配置

首次导入时，源鉴用本地 [BGE-M3](https://huggingface.co/BAAI/bge-m3) 为代码建立向量索引。已有完整模型目录可以直接复用。没有的话，在上一步的终端中运行以下命令下载模型并打印目录的绝对路径。

```powershell
& $env:REPONOESIS_PYTHON -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-m3', local_dir='models/bge-m3')"
(Resolve-Path .\models\bge-m3).Path
```

编辑仓库根目录的 `.env`，完整配置见 [`.env.example`](.env.example)。

| 配置项 | 用途 |
| --- | --- |
| `EMBEDDING_MODEL` | 填写 BGE-M3 模型目录的绝对路径。默认离线加载 |
| `EMBEDDING_DEVICE` | 默认 `auto`，也可以指定 `cpu` 或 `cuda` |
| `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` | 使用源码问答时，填写 OpenAI 兼容接口的地址、密钥和模型名 |

**哪些内容会发给外部服务？** 仓库解析和向量索引在本地完成。使用外部模型问答或重排时，问题和选中的代码或文档片段会发送给相应的服务商。阅读私有项目时，请先确认这些内容可以外发。

#### 3. 启动并导入项目

在项目根目录运行以下命令。新开 PowerShell 窗口后也可以用这两行启动。

```powershell
$env:REPONOESIS_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
.\start_all.bat
```

打开启动器显示的地址（默认 `http://127.0.0.1:5173`），进入「项目管理」。可以选择两种来源。

- **本地目录** 填写带有 `.git` 的仓库绝对路径，确保工作区干净。直接解压 GitHub 下载的 ZIP 会缺少版本信息。
- **公开 HTTPS Git** 填写公开仓库的 HTTPS 克隆地址。

点击「开始分析」，等索引建立后打开项目。下次启动可以直接从项目库继续阅读，之前的问答和引用也会保留。

### Windows 桌面版

桌面版使用 pywebview 打开独立窗口，与网页版共用同一套检索和问答逻辑。请按 [Windows x64 构建说明](desktop/START_HERE.md)准备发行目录。运行时需要 WebView2 Runtime、.NET Framework 4.6.2+、Git for Windows 和本地 BGE-M3 模型。

构建后双击发行目录中的 `源鉴.vbs`，在「设置」中填写 Git、模型目录和 API 配置。桌面版使用独立的用户数据目录，密钥通过 Windows DPAPI 加密保存在当前用户下。

## 跟着一条报错读 Click

假设你在写命令行工具时给一个选项设了 `nargs=-1`，Click 却提示 `nargs=-1 is not supported for options.`。这个限制写在哪儿？

为了让行号对得上，下面固定使用同一版 Click。在源鉴仓库之外另选一个目录，打开 PowerShell 获取示例源码。

```powershell
git clone --no-checkout https://github.com/pallets/click.git click-demo
git -C click-demo checkout --detach 6aabf099bfdd4c1e75fe8d0e0d4241372b988ab1
(Resolve-Path .\click-demo).Path
```

1. 把最后一行输出的路径粘贴到「项目管理 → 本地目录」，点击「开始分析」。
2. 打开 Click 项目，进入「源码探索 → 报错定位」，粘贴 `nargs=-1 is not supported for options.`，点击「查找源码候选」。
3. 找到 `Option._validate`，点击「打开抛错源码」，就能看到 [`src/click/core.py` 第 3188–3189 行](https://github.com/pallets/click/blob/6aabf099bfdd4c1e75fe8d0e0d4241372b988ab1/src/click/core.py#L3188-L3189)。

```python
if self.nargs == -1:
    raise TypeError("nargs=-1 is not supported for options.")
```

读到这里，就知道 Click 在检查选项时明确拒绝了 `-1`。如果还想弄清楚位置参数的规则，配好生成 API 后，可以把下面的问题复制到「源码问答」。

> 同样设置 `nargs=-1`，Click 对 `Option` 和 `Argument` 分别怎么处理？请给出两处实现的文件和行号。

遇到更长的报错时，[报错定位](docs/SOURCE_EXPLORATION.md)也支持粘贴 Python traceback。静态分析可以找出可能的抛错位置和外层条件，判断某次运行为什么走到这里，还要结合实际输入和调用过程。

## 检索与问答

### 一个问题会用到哪些代码？

导入时，源鉴用 Python AST 提取函数和类，记录每段代码所属的提交、文件路径、行号和内容哈希。SQLite 保存索引和问答记录，未变化的代码块可以复用已有向量。

提问时，关键词检索适合找 `Option._validate` 这样的具体名字，BGE-M3 语义检索则用来匹配「命令行参数怎么拆分」这类自然语言描述。两路结果合并后，源鉴从中选取相关片段交给模型。项目介绍等问题还可以用到已保存的 [README 等项目文档](docs/README_EVIDENCE.md)。

### RAG 和 Agent 怎么选？

- **RAG** 根据首轮检索找到的代码和文档回答。已经知道函数名，想看它怎么处理某个参数时，可以先用这个模式。
- **Agent** 会判断已有信息是否足够，必要时继续查找定义、补读函数或查看调用关系。涉及多个函数时可以试试，额外查询也会增加等待时间。展开「补查记录」可以查看实际调用过的工具。

两种模式都可以点击回答中的 `[E1]` 等引用核对原文。程序会检查引用所指的文件和行号，模型对代码的解释是否准确，还要对照实现来判断。

### 可选的检索增强

两项功能作用于首次代码检索，RAG 和 Agent 都能使用。

- **HyDE** 先让模型写一段可能的实现描述，再用这段描述寻找真实代码。假设内容只用于检索，不作为回答的证据。
- **重排序** 围绕原问题，给最多 20 个候选代码片段重新排序。候选可以来自同一文件的不同函数，也可以跨文件。默认复用当前生成模型，也可配置[百炼 qwen3-rerank](docs/BAILIAN_RERANK.md)。

网页版默认关闭这两项。用 `.\start_enhanced.bat` 启动可同时开启，也可以在 `.env` 中分别设置 `RETRIEVAL_HYDE_ENABLED` 和 `RETRIEVAL_RERANK_ENABLED`。桌面版可在「设置 → 检索增强」中单独开关。回答结束后，展开「本次执行摘要」可以查看增强是否成功或回退。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 默认端口被占用 | 换一对空闲端口，例如 `.\start_all.bat -BackendPort 8041 -FrontendPort 5221` |
| 已下载 BGE-M3，启动时仍提示模型不可用 | 检查 `EMBEDDING_MODEL` 是否指向包含权重、配置、分词器和模块文件的完整目录 |
| 用例对照里缺少测试 | 展开「补充同版本源码材料」，提供包含该次提交和测试文件的本地 Git 仓库 |
| 仓库有新提交，界面里还是旧代码 | 在「项目管理」中点击「检查更新」，核对版本后再点「确认更新」 |

更多环境配置和排查步骤见[安装与首次使用](docs/DELIVERY_FIRST_USE.md)。

## 开发与测试

| 目录 | 内容 |
| --- | --- |
| [backend/app](backend/app) | FastAPI 后端、仓库解析、检索和问答 |
| [frontend/src](frontend/src) | React + TypeScript 工作台和源码阅读器 |
| [desktop](desktop) | Windows 窗口、设置与便携包构建脚本 |

想顺着一次提问读源鉴自己的实现，可以从[混合检索](backend/app/services/hybrid_retriever.py)和[检索增强](backend/app/services/retrieval_enhancement.py)看起，再看 [Agent 如何决定下一步](backend/app/services/agent_core.py)、[工具怎样读取源码](backend/app/services/agent_tools.py)，最后看[回答生成与引用校验](backend/app/services/qa_agent.py)。报错定位和用例对照的入口在 [source_exploration.py](backend/app/services/source_exploration.py)。

在项目根目录运行以下命令。

```powershell
Push-Location backend
..\.venv\Scripts\python.exe -B -m unittest discover tests
Pop-Location
npm --prefix frontend test
npm --prefix frontend run build
```

[源码与本地数据说明](docs/GIT_SOURCE_STATE.md) · [第三方来源与分发说明](docs/DELIVERY_DISTRIBUTION_REVIEW.md)

## 项目背景

> 让每一次代码解释，都源于真实源码。

《源鉴（RepoNoesis）——面向真实代码仓库的证据驱动型持续学习智能体》获 2026 AIC 全球校园人工智能算法精英大赛（AI+软件创新赛道）东北赛区三等奖。
