# 智能出行 Agent 助手

基于 **MCP (Model Context Protocol)** + **LangGraph** 的智能出行 Agent 系统，支持天气查询、文件管理、地图导航等功能。

## 项目结构

```
smart-travel-agent/
├── api_server.py          # FastAPI 后端服务
├── client.py              # CLI 交互式客户端
├── client_simple.py       # 单次调用示例
├── weather_server.py      # 天气查询 MCP 服务器
├── write_server.py        # 文件写入 MCP 服务器
├── servers_config.json    # MCP 服务器配置
├── agent_prompts.txt      # Agent 提示词
├── requirements.txt       # Python 依赖
├── .env                   # 环境变量（API Key）
├── static/
│   └── index.html         # 前端可视化界面
├── output/                # 文件写入的输出目录（自动创建）
└── README.md
```

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate      # Linux/Mac
# venv\Scripts\activate       # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

编辑 `.env` 文件，填入你的 API Key：

```env
DASHSCOPE_API_KEY=your_key       # 通义千问 API Key（必需）
OPENWEATHER_API_KEY=your_key     # OpenWeather API Key（天气服务用）
MODEL=qwen-plus                  # 模型名称（可选）
```

**API Key 获取：**
- 通义千问：https://dashscope.console.aliyun.com/
- OpenWeather：https://openweathermap.org/api（免费注册）

> 💡 未配置 OpenWeather Key 时，天气服务会自动使用模拟数据。

### 3. 运行

**方式一：Web 界面（推荐）**

```bash
python api_server.py
```

然后浏览器打开 http://localhost:8000

**方式二：CLI 交互模式**

```bash
python client.py
```

**方式三：单次调用**

```bash
python client_simple.py
```

### 4. API 调用

```bash
# 聊天接口
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "北京今天天气怎么样？", "thread_id": "test"}'

# 查看可用工具
curl http://localhost:8000/tools

# 健康检查
curl http://localhost:8000/health
```

## 技术栈

| 组件 | 技术 |
|------|------|
| AI 框架 | LangGraph + LangChain |
| 工具协议 | MCP (Model Context Protocol) |
| 大模型 | 通义千问 (Qwen) |
| 后端 | FastAPI + Uvicorn |
| 前端 | HTML + CSS + JavaScript |
| 通信 | STDIO (本地) + SSE (远程) |

## 扩展

### 添加新工具

1. 创建新的 MCP Server 文件（参考 `weather_server.py`）
2. 在 `servers_config.json` 中注册
3. 重启服务即可自动加载

## License

MIT
