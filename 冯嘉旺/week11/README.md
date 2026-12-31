# 公司新闻整理 Skill 与 Harness

本项目实现了一个可复用的公司新闻整理 Skill，以及一套加载和使用 Skill 的命令行 Harness。用户输入公司及时间范围后，模型根据技能索引选择 Skill，按需读取说明与来源规则，再联网搜索并整理带链接的中文简报。

## 目录

```text
week11/
├── harness.py                              # 技能发现、模型循环和工具执行
├── test_harness.py                         # 不联网的关键流程测试
├── .env.example                            # 密钥配置示例
└── skills/
    └── company-news-brief/
        ├── SKILL.md                        # 触发条件、工作步骤和输出要求
        └── references/
            └── source_rules.md             # 需要时加载的来源核查规则
```

## 工作过程

1. Harness 扫描 `skills/*/SKILL.md`，从 frontmatter 提取名称和描述，构造技能索引。正文暂不放入模型上下文。
2. 模型根据任务选择 `load_skill`，Harness 读取所选 `SKILL.md` 并作为工具结果返回。
3. Skill 指示模型通过 `read_skill_reference` 加载来源规则；Harness 限制它只能读取已加载技能的 `references/` 中的 Markdown 文件。
4. 模型需要最新资料时调用 `web_search`；Harness 调用 DeepSeek Search API，并将标题、摘要、时间和链接返回模型。
5. 模型根据技能规范组织结果，区分事实、可能影响和待核查事项。Harness 限制对话最多 10 轮工具请求，搜索最多 2 次；上限后的搜索请求不会发送给搜索服务。

模型自主决定是否调用技能和工具；因此调用结果依赖问题和模型行为。搜索结果仅包含摘要，不等同于对原文全文的核查，重要信息应打开来源链接确认。相对日期范围由模型计算，可能出现天数偏差，使用前请核对起止日期。

## 环境与运行

需要 Python 3.9 或以上，无需安装第三方 Python 包。配置可用的 DeepSeek API Key：将 `.env.example` 复制为 `.env`，填写密钥：

```text
DEEPSEEK_API_KEY=你的密钥
```

程序从本目录的 `.env` 读取密钥。密钥不要提交到 Git。

在本目录运行：

```powershell
python harness.py "整理海康威视最近30天的公司新闻，列出事件日期和来源链接。"
```

也可以运行 `python harness.py` 进入交互模式，输入 `exit` 退出；每个问题独立处理。终端会显示发现 Skill、调用工具及工具结果的过程。

## 验证

```powershell
python -m unittest -v test_harness
```

自动测试不联网、不消耗 API 额度，覆盖按需加载、参考文件访问限制、模型调用工具和结果回填。另已使用海康威视新闻问题实测：模型发现并加载技能、读取参考文件、执行两次真实搜索并生成带来源的简报。搜索上限后的额外调用被拦截。

## 费用

模型使用 DeepSeek API，搜索使用客户端直接调用的 [DeepSeek Search API](https://api-docs.deepseek.com/zh-cn/guides/search/)。搜索请求和模型 Token 均可能产生费用，具体以官方当前价格为准；两者使用同一 API Key。
