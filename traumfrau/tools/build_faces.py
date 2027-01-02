"""Erzeugt faces/*.jpg, faces.json und triangles.json.
   python build_faces.py MODELLORDNER screen TEIL     (Kandidatinnen erzeugen und filtern, parallel startbar)
   python build_faces.py MODELLORDNER render TEIL VON (Auswahl gross rendern)
   python build_faces.py MODELLORDNER index           (Landmarken, Merkmale, Dreiecke)
   MODELLORDNER: sg/model.safetensors (StyleGAN2-ADA FFHQ), age/ und gen/ (fairface-Klassifikatoren), face.task (MediaPipe)."""
import sys, json, glob, pathlib, numpy as np, torch
M = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(__file__).resolve().parent.parent; step = sys.argv[2]; N = 300
torch.set_num_threads(2)

def screen(part, n=640, bs=16):
    from stylegan2 import Generator
    from transformers import ViTForImageClassification as V
    g = Generator(M / 'sg/model.safetensors'); age, gen = [V.from_pretrained(M / d).eval() for d in ('age', 'gen')]
    with torch.inference_mode(): # Die 256er-Zwischenstufe ist blass: lineare Farbkorrektur an 6 fertigen Bildern eichen
        w = g.w(torch.randn(6, 512, generator=torch.Generator().manual_seed(7)), .7); flat = lambda t: t.permute(0, 2, 3, 1).reshape(-1, 3)
        a = flat(g(w, 256)); b = flat(torch.nn.functional.interpolate(torch.cat([g(x[None]) for x in w]), (256, 256), mode='area'))
        A = torch.linalg.lstsq(torch.cat([a, torch.ones(len(a), 1)], 1), b).solution
    rnd = torch.Generator().manual_seed(1000 + part); ws, ps = [], []
    for _ in range(n // bs):
        w = g.w(torch.randn(bs, 512, generator=rnd), .7)
        with torch.inference_mode():
            x = (torch.einsum('bchw,cd->bdhw', g(w, 256), A[:3]) + A[3][None, :, None, None]).clamp(0, 1)
            x = torch.nn.functional.interpolate(x, (224, 224), mode='bilinear', antialias=True) * 2 - 1
            ps.append(torch.cat([age(x).logits.softmax(1), gen(x).logits.softmax(1)], 1)); ws.append(w)
    np.savez(M / f'screen{part}.npz', w=torch.cat(ws), p=torch.cat(ps))

# Sichtkontrolle, Zielbereich 20–40: wirkt älter, sehr jung, unklar, trägt Sonnenbrille oder Bild gestört
REJECT = {9, 26, 31, 38, 39, 40, 44, 45, 50, 51, 58, 64, 69, 70, 71, 75, 80, 85, 87, 90, 94, 102, 124, 135, 142, 145, 146, 149, 150, 154, 156, 162, 175,
          180, 181, 187, 191, 192, 201, 202, 206, 207, 210, 212, 214, 220, 232, 234, 237, 238, 242, 245, 253, 258, 263, 266}

def adult_woman(p):
    """Eindeutig Frau und erwachsen. Der Altersklassifikator vergibt nie unter ~5 % für «unter 20» (geglättete Labels),
    darum relative Schwellen: wenig Masse unter 20, deutlich mehr bei 30–49 als unter 20. Danach Sichtkontrolle (REJECT)."""
    teen = p[:, :3].sum(1)
    return (p[:, 9] > .9) & (teen < .14) & (p[:, 4:6].sum(1) > 1.3 * teen) & (p[:, 7:9].sum(1) < .12)

def chosen():
    fs = sorted(glob.glob(str(M / 'screen*.npz'))); d = [np.load(f) for f in fs]
    w, p = np.concatenate([x['w'] for x in d]), np.concatenate([x['p'] for x in d])
    ok = adult_woman(p); return w[ok], p[ok], len(w)

def render(part, of):
    from stylegan2 import Generator
    from PIL import Image
    from transformers import ViTForImageClassification as V
    age, gen = [V.from_pretrained(M / d).eval() for d in ('age', 'gen')]
    g = Generator(M / 'sg/model.safetensors'); w, _, n = chosen(); print(len(w), 'von', n)
    for i in range(part, min(len(w), N + 120), of):
        if i in REJECT: continue
        y = g(torch.tensor(w[i:i + 1]))
        with torch.inference_mode(): # zweite Prüfung am fertigen Bild
            s = torch.nn.functional.interpolate(y, (224, 224), mode='bilinear', antialias=True) * 2 - 1
            if not adult_woman(torch.cat([age(s).logits.softmax(1), gen(s).logits.softmax(1)], 1)).item(): print('verworfen', i); continue
        x = (y[0].permute(1, 2, 0) * 255).round().byte().numpy()
        Image.fromarray(x).resize((512, 512), Image.LANCZOS).save(OUT / f'faces/{i:03}.jpg', quality=86)

def index():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    from PIL import Image
    from scipy.spatial import Delaunay
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(M / 'face.task')), output_face_blendshapes=True))
    W = chosen()[0]; P, T, ids = [], [], []
    for f in sorted((OUT / 'faces').glob('*.jpg')):
        if int(f.stem) in REJECT: f.unlink(); continue
        a = np.array(Image.open(f)); r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a))
        if len(r.face_landmarks) != 1: print('ohne Gesicht:', f.name); continue
        q = np.array([[l.x, l.y] for l in r.face_landmarks[0]])[:468]
        d = lambda i, j: np.linalg.norm(q[i] - q[j]); s = {c.category_name: c.score for c in r.face_blendshapes[0]}
        width = d(234, 454); up = (q[10] - q[152]) / d(10, 152); top = (q[10] + up * .07) * 512  # Haaransatz
        x, y = np.clip(top.astype(int), 20, 491); hair = a[max(0, y - 40):y + 4, x - 20:x + 20].reshape(-1, 3) @ [.3, .59, .11]
        T.append([np.median(hair), (s['mouthSmileLeft'] + s['mouthSmileRight']) / 2, d(10, 152) / width, (d(159, 145) + d(386, 374)) / width, (d(0, 13) + d(14, 17)) / width])
        P.append(q); ids.append(int(f.stem))
    P, T = np.array(P), np.array(T); z = lambda a: (a - a.mean(0)) / a.std(0)
    T = np.clip(z(T), -3, 3); C = W[ids] - W[ids].mean(0); U, S, _ = np.linalg.svd(C, full_matrices=False)
    pc = U[:, :14] * S[:14]; pc = pc / pc[:, 0].std() * 1.2   # Latentraum: Typ, Stil, Gesichtsform
    V = np.hstack([T * .6, pc])
    e = np.linspace(0, 1, 7); B = np.array([p for t in e for p in ((t, 0), (t, 1))] + [p for t in e[1:-1] for p in ((0, t), (1, t))])
    full = lambda q: np.vstack([q, B]); tri = Delaunay(full(P.mean(0))).simplices
    names = ['hair', 'smile', 'long', 'eyes', 'lips']
    rows = [json.dumps(dict(file=f'faces/{i:03}.jpg', v=V[k].round(3).tolist(), t=dict(zip(names, T[k].round(2).tolist())), p=full(P[k]).round(4).ravel().tolist()), separators=(',', ':')) for k, i in enumerate(ids[:N])]
    (OUT / 'faces.json').write_text('[\n' + ',\n'.join(rows) + '\n]\n'); (OUT / 'triangles.json').write_text(json.dumps(tri.ravel().tolist(), separators=(',', ':')) + '\n')
    print(len(rows), 'Gesichter,', len(tri), 'Dreiecke')

{'screen': screen, 'render': render, 'index': index}[step](*map(int, sys.argv[3:]))
