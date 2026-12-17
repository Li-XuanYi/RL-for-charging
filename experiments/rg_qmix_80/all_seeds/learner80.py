"""Single-seed three-cell RG-QMIX. The caller owns the rollout and target schedule."""
import copy
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


N, A, H = 3, 16, 128


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ids", torch.eye(N))
        self.register_buffer("onehot", torch.cat([torch.eye(A), torch.zeros(1, A)]))
        self.enc = nn.Linear(4 + A + N, H)
        self.gru = nn.GRU(H, H, batch_first=True)
        self.head = nn.Linear(H, A)

        def hyper(width):
            return nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, width))

        self.w1, self.w2 = hyper(N * 256), hyper(256)
        self.b1 = nn.Linear(9, 256)
        self.b2 = nn.Sequential(nn.Linear(9, 256), nn.ReLU(), nn.Linear(256, 1))

    def unroll(self, obs, prev, hidden=None):
        """[B,T,N,4] and executed indices. The start index -1 maps to all zeros."""
        b, t = obs.shape[:2]
        inp = torch.cat((obs, self.onehot[prev.long()], self.ids.expand(b, t, N, N)), -1)
        x = F.relu(self.enc(inp)).transpose(1, 2).reshape(b*N, t, H)
        h0 = None if hidden is None else hidden.reshape(1, b*N, H).contiguous()
        h, _ = self.gru(x, h0)
        return h.reshape(b, N, t, H).transpose(1, 2)

    def mix(self, local, obs):
        # Keep the shared state at 9 components, excluding the local progress signal.
        s = obs[..., :3].reshape(-1, 9)
        w = self.w1(s).abs().view(-1, N, 256)
        x = F.elu((local.reshape(-1, N, 1) * w).sum(1) + self.b1(s))
        return ((x * self.w2(s).abs()).sum(-1) + self.b2(s).squeeze(-1)).reshape(local.shape[:-1])


# Store a contiguous episode on device with one transfer. All action indices
# and boolean flags are exactly representable in float32.
FIELDS = dict(o=(N,4), avail=(N,A), prev=(N,), a=(N,), exe=(N,), r=(), done=(),
              o2=(N,4), avail2=(N,A), valid=(), pair=(), cf_i=(), cf_a=(), cf_exe=(),
              cf_r=(), cf_done=(), cf_o2=(N,4), cf_avail2=(N,A))
SIZES = [int(np.prod(shape)) for shape in FIELDS.values()]


def unpack(x):
    return {key: part.reshape(*x.shape[:-1], *shape)
            for (key, shape), part in zip(FIELDS.items(), x.split(SIZES, -1))}


def pack(steps):
    data = torch.zeros(len(steps), sum(SIZES))
    d = {k: v.numpy() for k, v in unpack(data).items()}
    for key in ('o','avail','prev','a','exe','r','done','o2','avail2'):
        d[key][:] = np.asarray([s[key] for s in steps])
    d['valid'][:] = 1
    for j, step in enumerate(steps):
        cf = step.get('cf')
        if cf is None:
            continue
        i = int(cf['i'])
        if not 0 <= i < N or not 0 <= cf['a'] < A or not 0 <= cf['exe'] < A:
            raise ValueError("invalid alternative cell or action")
        if cf['a'] == step['a'][i] or cf['exe'] == step['exe'][i]:
            continue
        if not d['avail'][j, i, cf['a']]:
            raise ValueError("counterfactual request unavailable")
        d['pair'][j] = 1
        for key in ('i','a','exe','r','done','o2','avail2'):
            d['cf_'+key][j] = cf[key]
    return data


def ranking(gap, delta, threshold=1e-4):
    delta = delta.detach()
    used = delta.abs() > threshold
    # Cap highly uncertain outliers; normalize by total weight.
    weight = delta.abs().clamp_max(10.) * used
    loss = (weight * F.softplus(-delta.sign()*gap)).sum() / weight.sum().clamp_min(1e-6)
    return loss, used.sum()


class Learner:
    def __init__(self, device='cuda:0', seed=7, rank_weight=0.1, target_device=None):
        self.device = torch.device(device)
        self.target_device = torch.device(target_device or device)
        if 'cuda' in (self.device.type, self.target_device.type) and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.manual_seed(seed)
        self.explore = np.random.default_rng(seed)
        self.sample = np.random.default_rng(seed+702000)
        self.online = Network().to(self.device)
        self.target = copy.deepcopy(self.online).to(self.target_device).eval().requires_grad_(False)
        self.optimizer = torch.optim.RMSprop(self.online.parameters(), lr=2e-4)
        self.rank_weight = rank_weight
        self.replay = torch.empty(800, 60, sum(SIZES), device=self.device)
        self.lengths = np.zeros(800, np.int32)
        self.episodes = self.updates = 0
        self.reset()

    def reset(self):
        self.hidden = None

    @torch.inference_mode()
    def act(self, obs, avail, prev, epsilon):
        mask = np.asarray(avail, dtype=bool)
        if mask.shape != (N,A) or not mask.any(axis=1).all():
            raise ValueError('missing available request')
        o = torch.as_tensor(obs, device=self.device, dtype=torch.float32).reshape(1,1,N,4)
        p = torch.as_tensor(prev, device=self.device).reshape(1,1,N)
        self.hidden = self.online.unroll(o, p, self.hidden)
        values = self.online.head(self.hidden[0,0]).cpu().numpy()
        actions = np.where(mask, values, -np.inf).argmax(-1)
        if epsilon > 0:
            for i in range(N):
                if self.explore.random() >= epsilon:
                    continue
                actions[i] = self.explore.choice(np.flatnonzero(mask[i]))
        return actions

    def add_episode(self, steps):
        if not 1 <= len(steps) <= 60:
            raise ValueError('expected 1..60 transitions')
        data = pack(steps)
        i = self.episodes % len(self.lengths)
        self.replay[i].zero_()
        self.replay[i,:len(steps)].copy_(data)
        self.lengths[i] = len(steps)
        self.episodes += 1

    @torch.no_grad()
    def _bellman(self, h, obs2, exe, avail2, r, done):
        # Each branch processes o' for ALL cells from the same post-o hidden state.
        nxt = self.target.unroll(obs2[:,None], exe[:,None], h)[:,0]
        q = self.target.head(nxt).masked_fill(~avail2.bool(), -torch.inf).amax(-1)
        q = q.masked_fill(~avail2.bool().any(-1), 0.)
        next_v = self.target.mix(q, obs2)
        return r + .99 * torch.where(done.bool(), 0., next_v)

    @torch.no_grad()
    def _targets(self, batch, idx):
        d = unpack(batch)
        prefix = self.target.unroll(d['o'], d['prev']).reshape(-1,N,H)
        flat = unpack(batch.flatten(0,1))
        y = self._bellman(prefix, flat['o2'], flat['exe'], flat['avail2'], flat['r'], flat['done'])
        if idx.numel() == 0:
            return y, y.new_empty(0)
        i = flat['cf_i'][idx].long()
        alt_exe = flat['exe'][idx].scatter(1, i[:,None], flat['cf_exe'][idx,None])
        alt_y = self._bellman(prefix[idx], flat['cf_o2'][idx], alt_exe,
                              flat['cf_avail2'][idx], flat['cf_r'][idx], flat['cf_done'][idx])
        return y, y[idx] - alt_y

    def _loss(self, batch):
        d = unpack(batch)
        flat = unpack(batch.flatten(0,1))
        idx = flat['pair'].nonzero().flatten()
        # Submit target work first. Online kernels may run before the targets return.
        y, delta = self._targets(batch.to(self.target_device, non_blocking=True),
                                 idx.to(self.target_device, non_blocking=True))
        h = self.online.unroll(d['o'], d['prev'])
        q = self.online.head(h)
        chosen = q.gather(-1, d['a'].long().unsqueeze(-1)).squeeze(-1)
        v = self.online.mix(chosen, d['o'])
        y = y.to(self.device, non_blocking=True)
        td = ((v - y.view_as(v)).square() * d['valid']).sum() / d['valid'].sum()
        if idx.numel() == 0:
            return td, td.new_zeros(()), td.new_zeros(())
        i = flat['cf_i'][idx].long()
        gap = chosen.reshape(-1,N)[idx,i] - q.reshape(-1,N,A)[idx,i,flat['cf_a'][idx].long()]
        rank, count = ranking(gap, delta.to(self.device, non_blocking=True))
        return td, rank, count

    def update(self):
        if self.episodes < 4:
            return {}
        n = min(self.episodes, len(self.lengths))
        ids = self.sample.choice(n, size=min(32,n), replace=False)
        batch = self.replay[:, :int(self.lengths[ids].max())].index_select(
            0, torch.as_tensor(ids, device=self.device))
        self.optimizer.zero_grad(set_to_none=True)
        td, rank, pairs = self._loss(batch)
        loss = td + self.rank_weight * rank
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.online.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        l, t, r, p, g = torch.stack([loss.detach(), td.detach(), rank.detach(), pairs, grad]).tolist()
        return dict(loss=l, td=t, rank=r, pairs=int(p), grad_norm=g, updates=self.updates)

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        torch.save(dict(online=self.online.state_dict(), updates=self.updates), tmp)
        os.replace(tmp, path)

    def load(self, path):
        # Policy-only checkpoint, suitable for evaluation on a different GPU.
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(state['online'])
        self.updates = state['updates']
        self.sync_target()
        self.reset()
        return self
