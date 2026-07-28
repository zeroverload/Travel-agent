# 智能出行 Agent V1

> 基于 MCP + LangGraph 的状态机驱动智能出行规划助手

## 架构特点

- **状态机驱动**：IDLE → COLLECTING → PLANNING → REVIEWING → CONFIRMED → DELIVERED
- **结构化状态**：用 Pydantic Model 替代对话历史，Token 消耗 O(n²)→O(n)
- **工具路由器**：统一工具注册/调度/重试/降级
- **混合决策**：规则引擎（预算校验）+ LLM（方案生成）
- **可观测性**：TraceID + 结构化日志 + Metrics
- **Session 持久化**：Redis（主）+ 内存（降级）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY

# 3. 启动服务
python api_server.py
```

## 项目结构

```
├── api_server.py          # FastAPI 主服务（状态机驱动）
├── config/
│   ├── settings.py        # 应用配置
│   ├── rules.py           # 规则加载器
│   └── business_rules.yaml # 业务规则（可热加载）
├── state/
│   ├── models.py          # Pydantic 状态模型
│   └── machine.py         # LangGraph 状态机
├── agents/
│   └── planner.py         # Planner Agent（偏好提取 + 方案生成）
├── tools/
│   └── router.py          # 工具路由器 + 内置工具
├── memory/
│   └── store.py           # Redis + 内存双模式存储
├── observability/
│   └── middleware.py       # Trace + Metrics + 日志
└── static/
    └── index.html          # Web 前端
```

## API

| 接口            | 方法   | 说明                   |
| --------------- | ------ | ---------------------- |
| `/chat`         | POST   | 核心聊天（状态机驱动） |
| `/health`       | GET    | 健康检查               |
| `/sessions`     | GET    | 列出活跃 Session       |
| `/session/{id}` | GET    | Session 详情           |
| `/session/{id}` | DELETE | 删除 Session           |
| `/tools`        | GET    | 可用工具列表           |
| `/metrics`      | GET    | 监控指标               |

