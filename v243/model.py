"""Estimate intrinsic pCTR without pCTR inputs, then mix latent request intents."""
import torch
from torch import nn
from torch.nn import functional as F

# V203 compressed inputs that contain neither pCTR nor behavioural history.
CONTENT = [1, 2, 3, 16, *range(24, 30), *range(32, 36), 38, 39, 46, 47, *range(54, 96)]


def block(n, m, drop=0.):
    return nn.Sequential(nn.Linear(n, m), nn.LayerNorm(m), nn.SiLU(), nn.Dropout(drop))


def mean(z, ok):
    return (z * ok[..., None]).sum(1, keepdim=True) / ok.sum(1)[:, None, None].clamp_min(1)


class Intent(nn.Module):
    def __init__(self, mode='joint'):
        super().__init__()
        assert mode in ('joint', 'single', 'no_teacher', 'stop')
        self.mode = mode
        self.word = nn.EmbeddingBag(32769, 16, mode='sum', padding_idx=0)
        self.category = nn.Embedding(128, 8)
        self.location = nn.Embedding(2048, 6)
        self.content = nn.Sequential(block(len(CONTENT) + 64 + 14, 80, .07), block(80, 48))
        self.estimate = nn.Sequential(block(96, 32), nn.Linear(32, 3))
        self.rank = nn.Sequential(block(96 + 48 + 14 + 5, 96, .13), block(96, 64))
        self.keys = nn.Linear(64, 4)
        self.values = nn.Linear(64, 32)
        self.decide = nn.Sequential(block(64 + 32, 48, .10), nn.Linear(48, 3))
        self.route = nn.Sequential(block(64 + 32, 32, .08), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.tensor([.60, .46, .10]))
        self.offset = nn.Parameter(torch.tensor([0., -3.70, -2.6]))
        self.register_buffer('content_cols', torch.tensor(CONTENT))

    def words(self, tokens):
        tokens = tokens.flatten(1)
        hashed = ((tokens - 1) % 32768 + 1) * (tokens > 0)
        return F.normalize(self.word(hashed), dim=-1, eps=.01)

    def forward(self, x, title, query, loc, cat, ok):
        n, m = ok.shape
        def rep(v):
            return v.expand(-1, m, -1)
        q = rep(self.words(query)[:, None])
        t = self.words(title.flatten(0, 1)).reshape(n, m, -1)
        region = torch.cat([self.location(loc % 2048), rep(self.category(cat)[:, None])], dim=-1)
        clean = x.index_select(-1, self.content_cols)
        u = self.content(torch.cat([clean, 2*q, 2*t, 5*q*t, 2*(q-t).abs(), region], -1))
        e = self.estimate(torch.cat([u, rep(mean(u, ok))], -1))
        mu, rel, scale = e.unbind(-1)
        # Reconstruct the logit and the relative standing of the observed pCTR.
        sigma = .15 + F.softplus(scale)
        shock = ((x[:, :, 0] - mu) / sigma).clamp(-4., 4.)
        context = torch.stack([mu, rel, sigma, shock, x[:, :, 18]-rel], -1)
        if self.mode == 'no_teacher':
            context = torch.zeros_like(context)
        z = self.rank(torch.cat([x, u.detach() if self.mode == 'stop' else u, region,
                                 context.detach()], -1))
        # Four independently learned soft subsets of the current list.
        att = F.softmax(self.keys(z).masked_fill(~ok[..., None], -1.e4), dim=1)
        protos = att.transpose(1, 2) @ self.values(z)
        summary = mean(z, ok).expand(-1, 4, -1)
        route = self.route(torch.cat([summary, protos], -1)).squeeze(-1)
        if self.mode == 'single':
            route = route[:, :1]
            protos = protos[:, :1]
        h = protos.size(1)
        joint = torch.cat([z[:, None].expand(-1, h, -1, -1),
                           protos[:, :, None].expand(-1, -1, m, -1)], dim=-1)
        logits = self.decide(joint) + x[:, None, :, 0, None]*self.bias + self.offset
        hyp, action, contact = logits.unbind(-1)
        logw = F.log_softmax(route, dim=1)[:, :, None]
        hyp = F.log_softmax(hyp.masked_fill(~ok[:, None], -1.e4), dim=2)
        score = torch.logsumexp(logw + hyp, dim=1)
        avg = logw.exp()
        prob = (avg * torch.sigmoid(action)).sum(1)
        both = (avg * torch.sigmoid(action) * torch.sigmoid(contact)).sum(1)
        return score, prob, both, mu, rel, sigma, shock, avg.squeeze(-1)


def loss(outputs, x, y, ok, mode):
    score, prob, both, mu, rel, sd, shock, weights = outputs
    gain = y * ok
    pos = gain > 0
    disc = torch.arange(y.size(1))
    disc = (disc < 10).float() / torch.log2(2. + disc)
    ideal = (gain.sort(dim=1, descending=True).values * disc).sum(1).clamp_min(1.)
    n = pos.any(1).sum().clamp_min(1)
    target = -(score * gain).sum(1).div(ideal).sum() / n
    # Compare each labelled row only with lower-gain rows in its query.
    i, j = torch.where(pos)
    with torch.no_grad():
        cur = score.masked_fill(~ok, -1.e4).argsort(1, descending=True).argsort(1)
        wd = disc[cur]
        diff = (gain[i, j, None] - gain[i]).clamp_min(0.) * (wd[i, j, None] - wd[i]).abs() * ok[i]
        denom = score.new_zeros(len(score)).index_add_(0, i, diff.sum(1))
        w = diff / denom[i, None].clamp_min(1.e-5)
    pair = (F.softplus(score[i] - score[i, j, None])*w).sum() / n
    p = prob.clamp(1.e-6, .999999)
    action = F.binary_cross_entropy(p[ok], pos[ok].float())
    con = (both / p).clamp(1.e-6, .999999)
    contact = (F.binary_cross_entropy(con, (gain == 3).float(), reduction='none') * pos).sum() / pos.sum().clamp_min(1)
    # Robust Student t error for pCTR and auxiliary within-slate regression.
    delta = (x[:, :, 0] - mu) / sd
    error = sd.log() + 2. * torch.log1p(delta.square()/3.)
    teacher = ((error + .55 * F.smooth_l1_loss(rel, x[:, :, 18], reduction='none')) * ok).sum() / ok.sum()
    total = target + .35*pair + 2.*action + .22*contact
    if mode != 'no_teacher':
        total = total + .30 * teacher
    return total, torch.stack([target, pair, action, contact, teacher]).detach()


def summarize(out):
    score, prob, both, mu, rel, sd, shock, weights = out
    return torch.stack([score, (prob + 2.*both).clamp_min(1.e-8).log(), shock, rel, sd], -1)
