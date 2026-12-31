"""教师 PPO，学生历史接触重建、在线模仿与 PPO 混合训练。"""

import math

import torch
from torch import nn
from torch.distributions import Normal

from .features import PROPRIO, CONTACT, WIDTH

HISTORY = 10


def network(out):
    model = nn.Sequential(
        nn.Linear(WIDTH, 128), nn.LeakyReLU(), nn.Linear(128, 128), nn.LeakyReLU(), nn.Linear(128, out)
    )
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, math.sqrt(2))
    return model


def shifted(history, public):
    current = public[:, :PROPRIO, None].transpose(1, 2)
    if history is None:
        return current.expand(-1, HISTORY, -1)
    return torch.cat([history[:, 1:], current], 1)


class Policy(nn.Module):
    def __init__(self, student=False):
        super().__init__()
        self.student = student
        self.actor, self.value = network(18), network(1)
        self.std = nn.Parameter(torch.ones(18))
        if student:
            self.lstm = nn.LSTM(PROPRIO, 64, 3, batch_first=True)
            self.predict = nn.Linear(64, CONTACT)

    def student_input(self, public, history):
        latent = self.predict(self.lstm(history)[0][:, -1])
        return torch.cat([public[:, :PROPRIO], latent, public[:, PROPRIO:]], 1)

    def distribution(self, obs):
        return Normal(self.actor(obs), self.std)

    @torch.no_grad()
    def act(self, public, expert, history, deterministic):
        if self.student:
            history = shifted(history, public)
            obs = self.student_input(public, history)
        else:
            obs = expert
        dist = self.distribution(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, history, dist.mean


def advantages(rewards, values, bootstrap, done):
    out = torch.empty_like(rewards)
    adv = 0.0
    for j in reversed(range(len(rewards))):
        adv = rewards[j] - values[j] + (~done[j]) * 0.996 * (bootstrap + 0.95 * adv)
        out[j] = adv
        bootstrap = values[j]
    return out


class Learning:
    def __init__(self, teacher=None, device="cuda"):
        self.model = Policy(teacher is not None).to(device)
        self.teacher = teacher
        if teacher is not None:
            self.model.actor.load_state_dict(teacher.actor.state_dict())
            self.model.value.load_state_dict(teacher.value.state_dict())
            self.model.std.data.copy_(teacher.std.detach())
            teacher.requires_grad_(False)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=5e-4)

    def update(self, samples, last, step):
        m = self.model
        mix = min(1.0, step / 2000) if m.student else 1.0
        public, expert, history, actions, mu, rewards, valid, done = samples
        with torch.no_grad():
            values = m.value(expert).squeeze(-1)
            adv = advantages(rewards, values, m.value(last).squeeze(-1), done)
            target = values + adv
            x, p, a, means, y, v = [b[valid] for b in (expert, public, actions, mu, target, values)]
            h = history[valid] if m.student else None
            norm = adv[valid]
            norm = (norm - norm.mean()) / (norm.std() + 1e-8)
            sigma = m.std.detach().clone()
            old_lp = Normal(means, sigma).log_prob(a).sum(-1)
            if m.student:
                teacher_action = self.teacher.actor(x)
                cached = self.model.student_input(p, h)
        if len(x) < 4:
            raise ValueError("有效训练样本不足")
        losses = []
        for _ in range(4):
            for idx in torch.randperm(len(x), device=x.device).chunk(4):
                inp = m.student_input(p[idx], h[idx]) if m.student else x[idx]
                # 上游的 PPO 部分使用采样时的接触编码，编码器由重建和模仿监督。
                dist = m.distribution(cached[idx] if m.student else x[idx])
                with torch.no_grad():
                    kl = torch.distributions.kl_divergence(Normal(means[idx], sigma), dist).sum(1).mean()
                    group = self.optim.param_groups[0]
                    if kl > 0.02:
                        group["lr"] = max(1e-5, group["lr"] / 1.2)
                    elif 0 < kl < 0.005:
                        group["lr"] = min(1e-2, group["lr"] * 1.2)
                ratio = (dist.log_prob(a[idx]).sum(-1) - old_lp[idx]).exp()
                pg = -torch.minimum(ratio * norm[idx], ratio.clamp(0.8, 1.2) * norm[idx]).mean()
                val = m.value(x[idx]).squeeze(-1)
                clipped = v[idx] + (val - v[idx]).clamp(-0.2, 0.2)
                vf = torch.maximum((val - y[idx]).square(), (clipped - y[idx]).square()).mean()
                loss = mix * (pg + 0.5 * vf)
                if m.student:
                    truth = x[idx, PROPRIO : PROPRIO + CONTACT]
                    estimated = inp[:, PROPRIO : PROPRIO + CONTACT]
                    loss += (truth - estimated).square().mean()
                    loss += 0.1 * (1 - mix) * (m.actor(inp) - teacher_action[idx]).square().mean()
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
                self.optim.step()
                with torch.no_grad():
                    m.std.clamp_(min=0.2)
                losses.append(loss.detach())
        return dict(
            loss=float(torch.stack(losses).mean()),
            lr=group["lr"],
            mix=mix,
            mean_std=float(m.std.detach().mean()),
            valid_steps=len(x),
        )
