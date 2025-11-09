# Routing Agent

当前代码仅为展示 Routing Agent 的基础逻辑, 不建议进行复现, 也不建议作为 codebase 开发自己的智能体, 建议使用 Tracing Planning Agent, Tracing Routing Agent 作为 codebase 开发.

## Router Agent 的核心工作流程
Routing Agent 工作机制
输入：Plan 对象
Routing Agent 收到的输入是一个 Plan，这是 Planning Agent 生成的任务分解计划。Plan 里面包含：
- 目标 (goal)：用户想要完成的总体目标
- 任务列表 (tasks)：把总目标拆分成的多个子任务，每个子任务有：
  - 任务名称
  - 任务描述（说明这个子任务要做什么）
  - 依赖关系（哪些任务需要先完成）
- 可用的 Agent 列表：Planning Agent 提供的可以使用的 Agent 地址
处理过程
1. 获取 Agent 信息
  - Router 去调用 Agent Management API，获取所有可用 Agent 的信息
  - 每个 Agent 返回它的 Agent Card（包含名字、描述、URL）
  - Agent Card 的 description 字段就是 Agent Skill 的描述，说明这个 Agent 能做什么
2. 为每个子任务选择 Agent
  - 对于 Plan 中的每个子任务，Router 把"子任务描述"和"所有 Agent 的 description（技能描述）"一起发给 LLM
  - LLM 分析：这个子任务需要什么能力？哪个 Agent 的技能最匹配？
  - LLM 选出最合适的 Agent
3. 执行任务
  - 按照依赖关系，依次调用选好的 Agent 去执行对应的子任务
  - 前一个任务的结果会传递给后面依赖它的任务
输出：执行结果
Routing Agent 最终返回给调用方（通常是 Planning Agent）：
- 执行状态：成功或失败
- 每个子任务的执行结果
- 最终的输出内容：根据所有子任务的结果汇总得到的最终答案
核心思想
简单来说，Routing Agent 就是个"智能调度员"：
- 拿到一个分解好的任务计划
- 根据任务描述和Agent 技能描述进行匹配
- 找到最合适的 Agent 去干活
- 把结果返回
整个过程的关键就是：用 LLM 的理解能力，把"任务需求"和"Agent 能力"进行语义匹配，而不是简单的关键词匹配。



## 代码复现(强烈不推荐)

1. 将代码复制到你要运行的路径.
2. 使用 uv 根据 pyproject.toml 配置环境
3. 启动命令: 
```sh
export API_KEY=YOUR_API_EKY && uv run .
```

免责声明:
1. 当前代码不一定代表最新版本, 但 Routing Agent 基础逻辑已固定, 不会大改.
2. 当前目录并不受保护, 任何人都有写入权限(平台原因, 助教无能为力), 完备版本请联系助教获得.
