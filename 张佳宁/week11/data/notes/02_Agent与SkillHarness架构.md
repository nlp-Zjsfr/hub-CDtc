# Agent、Tool Calling 与 Skill Harness 复习笔记

## 1. Agent 的核心公式
`Agent = Model + Harness`。大模型（Model）负责推理与决策；Harness（运行宿主）负责把工具、循环控制、状态记忆、技能加载与安全边界组装起来。区分「固定流程程序」与「Agent」的关键不在于有没有用大模型，而在于**下一步动作由代码写死还是由模型根据已获得的观察结果现场决定**。

## 2. 三种工具接入方式对比
- **Function Calling**：将结构化 JSON Schema 直接传给模型，进程内调用函数。优点是参数约束强、延迟最低；缺点是工具增多时会占用大量上下文 Token。
- **CLI 模式**：只暴露一个命令执行工具，通过子进程运行命令行。优点是极省 Schema 上下文；缺点是没有参数 Schema 兜底，且必须做子命令白名单与禁用 `shell=True` 防注入。
- **MCP（Model Context Protocol）**：通过标准协议（如 stdio JSON-RPC）连接独立 Server，支持 `list_tools` 自动发现与跨客户端复用，适合工具生态解耦。

## 3. 工具返回内容即提示词
工具的返回值会被原样拼回对话上下文，直接决定模型下一步行为：
1. 必须区分「查无数据（empty）」与「接口故障（exec_error）」，否则模型会盲目重试或编造答案。
2. 参数错误时必须给出期望格式与正确示例，防止模型原样重发。
3. 步数上限耗尽时，应再给模型一次不带工具的收尾总结调用，避免浪费已查到的证据。

## 4. Skill 与渐进式披露（Progressive Disclosure）
Skill 是包含 `SKILL.md`（YAML 元信息 + 执行 SOP）和可选脚本/模板的独立目录。Harness 启动时只向 System Prompt 注入所有 Skill 的 `name` 和 `description`，只有当大模型判断某个 Skill 匹配当前任务时，才调用 `load_skill` 按需读取完整指令，兼顾扩展性与上下文效率。
