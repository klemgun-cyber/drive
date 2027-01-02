"""Minimaler StyleGAN2-Generator (nur Inferenz, CPU) für FFHQ-Gewichte im safetensors-Format."""
import math, torch, torch.nn.functional as F
from safetensors import safe_open

class Generator:
    def __init__(self, path):
        with safe_open(path, 'pt') as f:
            self.t = {k[10:]: f.get_tensor(k) for k in f.keys() if k.startswith('generator.')}
        k = torch.tensor([1., 3., 3., 1.]); self.k = torch.outer(k, k) / 64 * 4

    def w(self, z, psi):
        x = z / z.square().mean(1, keepdim=True).add(1e-8).sqrt()
        for i in range(8):
            x = F.leaky_relu(F.linear(x, self.t[f'mapping.fc{i}.weight'] * .01 / math.sqrt(512), self.t[f'mapping.fc{i}.bias'] * .01), .2) * math.sqrt(2)
        a = self.t['mapping.w_avg']; return a + psi * (x - a)

    def style(self, p, w): return F.linear(w, self.t[p + '.affine.weight'] / math.sqrt(512), self.t[p + '.affine.bias'])
    def blur(self, x, **kw): c = x.shape[1]; return F.conv2d(x, self.k.expand(c, 1, 4, 4), groups=c, **kw)

    def conv(self, p, x, w, up=False):
        W = self.t[p + '.weight']; s = self.style(p, w); x = x * s[:, :, None, None]  # Stil auf Aktivierungen statt Gewichte: gleichwertig, schneller
        if up: x = self.blur(F.conv_transpose2d(x, W.transpose(0, 1), stride=2), padding=1)
        else: x = F.conv2d(x, W, padding=1)
        x = x * (s.square() @ W.square().sum((2, 3)).T + 1e-8).rsqrt()[:, :, None, None]
        x = x + self.t[p + '.noise_const'] * self.t[p + '.noise_strength'] + self.t[p + '.bias'][None, :, None, None]
        return (F.leaky_relu(x, .2) * math.sqrt(2)).clamp(-362, 362)

    def rgb(self, p, x, w):
        b, c, h, _ = x.shape; s = self.style(p, w) / math.sqrt(c)
        return F.conv2d(x * s[:, :, None, None], self.t[p + '.weight'], self.t[p + '.bias']).clamp(-256, 256)

    @torch.inference_mode()
    def __call__(self, w, res=1024):
        x = self.t['synthesis.b4.const'].expand(len(w), -1, -1, -1); img = None; r = 4
        while r <= res:
            p = f'synthesis.b{r}'
            if r > 4:
                x = self.conv(p + '.conv0', x, w, up=True)
                img = F.conv_transpose2d(img, self.k.expand(3, 1, 4, 4), stride=2, padding=1, groups=3)
            x = self.conv(p + '.conv1', x, w); y = self.rgb(p + '.torgb', x, w)
            img = y if img is None else img + y; r *= 2
        return ((img + 1) / 2).clamp(0, 1)
