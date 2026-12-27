---
name: qmm_doc_lookup
description: 在 QMM 文档仓里定位模块文档，核对 KPI / 页面 / 接口的现行口径，并标明出处与待确认项
when_to_use: 用户询问某个 KPI 或页面的口径、分子分母、该看哪份 PRD/Tech Spec、需求改动要同步哪些文档时
triggers: 口径,分子,分母,PRD,Tech Spec,TechSpec,客户沟通,Open Question,该看哪份,同步文档,文档,KPI,需求
version: 1
---

# QMM 文档口径速查

## 步骤

1. **先定模块**：读 `AGENTS.md`。需要模块对照时再调 `read_skill_ref`，`name=module_map.md`。
   把问题归到 `01Overall` / `KPI-Dashboard` / `Team_KPI` / `projectAnalysis` / `qmsNew` / `llDatabase` 之一。
2. **再搜文档**：用 `search_doc`，`query` 写 KPI 名、页面名或规则关键词；能判断模块时带上 `module`。
   同一问题至少覆盖三类材料：现行 PRD 或 Tech Spec、客户沟通版（如果有）、Open Questions。
3. **读原文**：对命中的关键文件调 `read_doc`。先读文首变更记录，再读口径 / 字段 / 验收章节。
   片段不能当结论。一份文件读不完就分段读，不要凭文件名补全。
4. **判定现行口径**：冲突时按 `read_skill_ref` 的 `conflict_rules.md` 处理。
   文首最新变更记录优先于旧正文；PRD / Tech Spec 优先于客户沟通版；Open Questions 一律标「待确认」。
5. **给出处**：每条结论写文件路径 + 依据（变更日期或章节名）。文档没写的数字、阈值、筛选条件不要补。
6. **列同步范围**：如果用户在问「这次改动要改哪些文档」，列出应核对的 PRD、Tech Spec、API 映射，不改文件。

## 输出格式

```
问题：<用户原话>
模块：<目录>
现行口径：
- <规则>    出处：<path>（<日期或章节>）
冲突与取舍：
- <材料A> vs <材料B>：采用 <哪边>，因为 <规则>
待确认：
- <Open Question 或文档未写清的点>
建议接着读：
- <path>
```

## 自检

- [ ] 每条口径都有路径，路径来自工具返回
- [ ] 没有把客户沟通版或 Open Question 写成已交付规则
- [ ] 变更记录和正文冲突时，写明采用了哪一边
- [ ] 文档没写的内容明确说「文档未给出」，不编造

## 常见坑

- 同一 KPI 会同时出现在 PRD、Tech Spec、客户沟通版、API 映射里，只读一份容易拿到旧口径
- 文首变更记录通常新的在前，不要把文末初版说明当成现状
- Database Setting 的 Comments / 维护卡片通常不改变 KPI 计算，除非文档明确写了会改
- `knowledge/INDEX.md` 若仍是空模板，不要假装地图已经建成，回到模块 PRD 本身
