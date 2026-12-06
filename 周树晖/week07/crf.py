"""线性链 CRF，改编自本周课件 code/common/crf.py 的 CRF 类。"""
import torch
from torch import nn
NEG_INF = -1e4

class CRF(nn.Module):
    """
    Linear-chain CRF。

    参数形状（batch_first=True，即 emissions=(B, L, C)）：
      transitions      (C, C)   transitions[i][j] = 从标签 i 转移到标签 j 的分数
      start_transitions(C,)     序列第一个标签的「入场分」
      end_transitions  (C,)     序列最后一个标签的「出场分」

    三个参数都可学习：模型会自动学到「O→B 很常见、O→I 几乎不可能」，
    所以即使不显式加约束，非法序列也会变少（但不会归零）。
    """

    def __init__(self, num_tags: int, constraint: torch.Tensor | None=None, start_constraint: torch.Tensor | None=None, batch_first: bool=True):
        super().__init__()
        assert batch_first, '本项目统一用 batch_first=(B, L, C)'
        self.num_tags = num_tags
        self.batch_first = batch_first
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        if constraint is None:
            constraint = torch.ones(num_tags, num_tags, dtype=torch.bool)
        self.register_buffer('constraint', constraint.bool(), persistent=True)
        if start_constraint is None:
            start_constraint = torch.ones(num_tags, dtype=torch.bool)
        self.register_buffer('start_constraint', start_constraint.bool(), persistent=True)

    def _effective_transitions(self) -> torch.Tensor:
        """实际参与计算的转移矩阵：非法转移处填 -1e4（≈ 禁止）。"""
        if self.constraint.all():
            return self.transitions
        return self.transitions.masked_fill(~self.constraint, NEG_INF)

    def _effective_start(self) -> torch.Tensor:
        """实际参与计算的入场分：非法开头处填 -1e4（≈ 禁止）。"""
        if self.start_constraint.all():
            return self.start_transitions
        return self.start_transitions.masked_fill(~self.start_constraint, NEG_INF)

    def _gather_emit(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        """按标签 id 取发射分数：emissions (B,L,C) + tags (B,L) → (B,L)。"""
        return emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1)

    def _gold_score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, C = emissions.shape
        trans = self._effective_transitions()
        emit = self._gather_emit(emissions, tags)
        score = self._effective_start()[tags[:, 0]] + emit[:, 0]
        for i in range(1, L):
            step = trans[tags[:, i - 1], tags[:, i]] + emit[:, i]
            score = score + step * mask[:, i].to(score.dtype)
        seq_ends = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, seq_ends.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score

    def _forward_algorithm(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        alpha[b][i][c] = 「走到第 i 个 token、停在标签 c」的全部路径分数的 log-sum-exp。

        递推：alpha[:, i, :] = logsumexp_{c'} ( alpha[:, i-1, c'] + T[c'][:] ) + emit[:, i, :]
        用 logsumexp（不是 max）—— 因为要的是「所有路径的和」，不是最优路径；
        这正是 CRF 训练（前向）和 CRF 解码（维特比）的唯一区别。
        """
        B, L, C = emissions.shape
        trans = self._effective_transitions()
        alpha = self._effective_start().unsqueeze(0) + emissions[:, 0]
        for i in range(1, L):
            scores = alpha.unsqueeze(2) + trans.unsqueeze(0) + emissions[:, i].unsqueeze(1)
            new_alpha = torch.logsumexp(scores, dim=1)
            m = mask[:, i].unsqueeze(1).bool()
            alpha = torch.where(m, new_alpha, alpha)
        return torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)

    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        返回 batch 平均的 -log P(y|x) = mean(logZ - S)。

        注意 tags 里的 PAD 位置在这里**不被当成 -100 处理**：
        调用方要先把 -100 换成 0，并保证 mask 在这些位置为 0（本项目 train_bio.py 里就是这么做的）。
        """
        mask = mask.bool()
        logZ = self._forward_algorithm(emissions, mask)
        gold = self._gold_score(emissions, tags, mask)
        return (logZ - gold).mean()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor, return_scores: bool=False):
        """
        维特比：返回 list[list[int]]（每个样本一条标签路径，长度 = 真实 token 数，不含 PAD）。

        和训练时的区别只有一步：递推里的 logsumexp 换成 max（只留最优前驱），
        并用 backpointers 记住每一步选了哪个前驱，最后回溯。
        可选 return_scores=True 一并返回每条路径的归一化对数概率 exp(S-logZ)，
        给 service 层做「置信度低 → needs_review」用。
        """
        mask = mask.bool()
        B, L, C = emissions.shape
        trans = self._effective_transitions()
        alpha = self._effective_start().unsqueeze(0) + emissions[:, 0]
        backpointers = torch.zeros(B, L, C, dtype=torch.long, device=emissions.device)
        for i in range(1, L):
            scores = alpha.unsqueeze(2) + trans.unsqueeze(0)
            best_score, best_prev = scores.max(dim=1)
            new_alpha = best_score + emissions[:, i]
            m = mask[:, i].unsqueeze(1).bool()
            alpha = torch.where(m, new_alpha, alpha)
            backpointers[:, i] = best_prev
        final_scores = alpha + self.end_transitions.unsqueeze(0)
        best_last = final_scores.argmax(dim=1)
        lengths = mask.long().sum(dim=1)
        paths = []
        for b in range(B):
            Lb = int(lengths[b].item())
            tag = int(best_last[b].item())
            path = [tag]
            for i in range(Lb - 1, 0, -1):
                tag = int(backpointers[b, i, tag].item())
                path.append(tag)
            paths.append(path[::-1])
        if not return_scores:
            return paths
        scores = []
        for b, path in enumerate(paths):
            seq_len = max(len(path), 1)
            tag_t = torch.tensor(path, dtype=torch.long, device=emissions.device)
            emit = self._gather_emit(emissions[b:b + 1, :seq_len], tag_t.unsqueeze(0)).squeeze(0)
            trans_sum = trans[tag_t[:-1], tag_t[1:]].sum() if seq_len > 1 else torch.zeros((), device=emissions.device)
            path_score = self._effective_start()[tag_t[0]] + emit.sum() + trans_sum + self.end_transitions[tag_t[-1]]
            sub_mask = mask[b:b + 1, :seq_len]
            logZ = self._forward_algorithm(emissions[b:b + 1, :seq_len], sub_mask)
            scores.append(float(torch.exp((path_score - logZ[0]) / max(seq_len, 1)).clamp(0.0, 1.0).item()))
        return (paths, scores)
