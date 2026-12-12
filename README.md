# 源鉴 RepoNoesis

让每一次代码解释，都源于真实源码。

源鉴是一个在本地运行的 Python 仓库阅读工具。导入项目后，你可以直接问一个函数是怎么实现的，也可以从一条报错或一组测试用例开始读。点击回答里的引用，就能打开同一版本的文件，定位到对应的源码行。

目前主要面向 Windows 上的中小型 Python Git 仓库，提供网页版和 Windows 桌面版。

## 从哪里开始读

导入 [Click 示例仓库](docs/DELIVERY_FIRST_USE.md#5-第一次导入仓库)后，可以试试下面几个例子。

| 入口 | 操作示例 | 结果 |
| --- | --- | --- |
| 项目地图 | 搜索 `shell_completion.py` | 文件在仓库中的位置和源码全文 |
| 源码问答 | 开启路径解析后，`Path.convert` 检查读写和执行权限时分别用哪条路径？ | 两处判断的区别，以及对应的文件和行号 |
| 源码探索 → 报错定位 | 粘贴 `nargs=-1 is not supported for options.` | 可能抛出这条错误的函数、语句和外层判断条件 |
| 源码探索 → 用例对照 | 搜索 `split_arg_string`，比较普通空格与转义空格 | 两组输入、作者预期的拆分结果、原始断言和候选实现 |

源鉴通过静态分析读取仓库，无需安装被分析项目的依赖，也不会运行它的代码或测试。[报错定位](docs/SOURCE_EXPLORATION.md)还支持粘贴 Python traceback。实际触发原因需要结合运行时的输入和调用过程判断。

## 快速开始

### 网页版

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

首次导入需要用本地 [BGE-M3 模型](https://huggingface.co/BAAI/bge-m3)建立向量索引。准备好完整模型目录后，编辑仓库根目录的 `.env`。

| 配置项 | 用途 |
| --- | --- |
| `EMBEDDING_MODEL` | 填写 BGE-M3 模型目录的绝对路径。默认离线加载 |
| `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` | 使用源码问答时，填写 OpenAI 兼容接口的地址、密钥和模型名 |

在同一个 PowerShell 窗口运行 `.\start_all.bat`，打开启动器显示的地址（默认 `http://127.0.0.1:5173`）。

在「项目管理」中填写本地 Git 仓库的绝对路径（工作区需干净），或输入公开仓库的 HTTPS Git 地址，点击「开始分析」。索引完成后即可打开项目。下次启动时可以从项目库继续阅读，查看之前的问答和引用。

浏览源码、定位报错和对照用例无需生成 API。使用外部模型问答或重排时，问题和选中的代码或文档片段会发送给相应的服务商。

模型下载、示例仓库版本和常见启动问题见[安装与首次使用](docs/DELIVERY_FIRST_USE.md)。

### Windows 桌面版

桌面版使用 pywebview 打开独立窗口，与网页版共用同一套检索和问答逻辑。仓库提供 Windows x64 桌面版的[构建说明](desktop/START_HERE.md)。构建后双击发行目录中的 `源鉴.vbs`，在「设置」中填写 Git、模型目录和 API 配置。桌面版使用独立的用户数据目录，密钥由当前 Windows 用户加密保存。

## 检索与问答

源鉴用 Python AST 提取函数、类和行号，将索引与问答记录保存在 SQLite 中。检索时同时匹配关键词和代码语义，也能查找已保存的 [README 等项目文档](docs/README_EVIDENCE.md)。

- **RAG** 根据首轮检索找到的代码和文档回答问题。
- **Agent** 可以根据已有信息继续查找定义、补读函数或查看调用关系。展开补查记录就能看到它查了什么。

两种模式都支持按需开启以下选项，作用于首次代码检索。

- **HyDE** 先生成一段假设性的实现描述，用它补充搜索真实代码。这段描述只用于检索。
- **重排序** 按原问题与候选代码片段的相关性调整顺序。默认复用当前生成模型，也可配置[百炼 qwen3-rerank](docs/BAILIAN_RERANK.md)。

网页版默认关闭这两项。用 `.\start_enhanced.bat` 启动可同时开启，也可以按[配置示例](.env.example)在 `.env` 中分别设置 `RETRIEVAL_HYDE_ENABLED` 和 `RETRIEVAL_RERANK_ENABLED`。桌面版可在「设置 → 检索增强」中单独开关。

## 开发与测试

| 目录 | 内容 |
| --- | --- |
| [backend/app](backend/app) | FastAPI 后端、仓库解析、检索和问答 |
| [frontend/src](frontend/src) | React + TypeScript 工作台和源码阅读器 |
| [desktop](desktop) | Windows 窗口、设置与便携包构建脚本 |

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

《源鉴（RepoNoesis）——面向真实代码仓库的证据驱动型持续学习智能体》获 2026 AIC 全球校园人工智能算法精英大赛（AI+软件创新赛道）东北赛区三等奖。
