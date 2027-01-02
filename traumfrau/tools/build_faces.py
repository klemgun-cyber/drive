"""Erzeugt den Bildpool: faces/*.jpg (Bögen mit je 2×2 Gesichtern), faces.json und triangles.json.

   python build_faces.py M plan NAME ANZAHL SEED [GEMISCHT]   Kandidatinnen wählen; lernt aus allen bisher gerenderten
                                                              (Alter, Blond, Rot), beim ersten Mal zufällig
   python build_faces.py M render NAME TEIL VON               rendern und prüfen, parallel startbar
   python build_faces.py M pack                               Landmarken, Merkmale und Bögen schreiben

   M: sg/model.safetensors (StyleGAN2-ADA FFHQ), age/ und gen/ (fairface-Klassifikatoren),
      face.task und hair.tflite (MediaPipe face_landmarker und selfie_multiclass_256x256)."""
import sys, json, pathlib, numpy as np, torch
M = pathlib.Path(sys.argv[1]); HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE.parent; F = torch.nn.functional

def adult_woman(p):
    """Eindeutig Frau, wirkt 20–40. Der Altersklassifikator vergibt nie unter ~5 % für «unter 20» (geglättete Labels),
    darum relative Schwellen. Danach folgt immer eine Sichtkontrolle (reject.txt)."""
    teen = p[:3].sum(); return bool(p[9] > .9 and teen < .14 and p[4:6].sum() > 1.3 * teen and p[7:9].sum() < .12 and p[5:9].sum() < .16)

def hair_meter():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    from skimage.color import rgb2lab
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(M / 'hair.tflite')), output_confidence_masks=True))
    def hair(u): # mittlere Haarfarbe in Lab
        r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=u)); m = np.squeeze(r.confidence_masks[1].numpy_view()) > .6
        return np.median(rgb2lab(u)[m], 0) if m.mean() > .02 else np.full(3, np.nan)
    return hair

def done(): return [(f, np.load(f)) for f in sorted(M.glob('pool_*/*.npz'))]
def ridge(X, y, l):
    m, c = X.mean(0), y.mean(0); A = X - m; B = np.linalg.solve(A.T @ A + l * np.eye(512), A.T @ (y - c)); return lambda Z: (Z - m) @ B + c

def plan(name, n, seed, mixed='0'):
    from stylegan2 import Generator
    n = int(n); g = Generator(M / 'sg/model.safetensors'); d = [x for _, x in done()]; rnd = np.random.default_rng(int(seed))
    Z = torch.cat([g.w(torch.randn(5000, 512, generator=torch.Generator().manual_seed(int(seed) + i)), .7) for i in range(60 if d else 1)]).numpy()
    if d:
        W, P = np.stack([x['w'] for x in d]), np.stack([x['p'] for x in d]); q = np.clip(P[:, 9], 1e-4, 1 - 1e-4)
        Y = np.stack([np.log(q / (1 - q)), P[:, :3].sum(1), P[:, 5:9].sum(1)], 1); s = ridge(W, Y, 30.)(Z) / Y.std(0) @ [1, -2, -1.2]
        Z = Z[np.argsort(-s)[:len(Z) * 15 // 100]]
        h = [x for x in d if x['ok'] and not np.isnan(x['c'][0])]; C = ridge(np.stack([x['w'] for x in h]), np.stack([x['c'] for x in h]), 10.)(Z)
        L, a, b = ((C - C.mean(0)) / C.std(0)).T
        blond = np.argsort(-(L + .8 * b - .3 * a))[:n // 2]; red = [i for i in np.argsort(-(a + .5 * b + .2 * L)) if i not in set(blond)][:n - len(blond)]
        ids = np.unique(np.concatenate([blond, red, rnd.choice(len(Z), int(n * float(mixed)), False)]).astype(int))
    else: ids = np.arange(n)
    rnd.shuffle(ids); np.save(M / f'plan_{name}.npy', Z[ids]); print(len(ids))

def render(name, part, of):
    from stylegan2 import Generator
    from PIL import Image
    from transformers import ViTForImageClassification as V
    torch.set_num_threads(1); D = M / f'pool_{name}'; D.mkdir(exist_ok=True); W = np.load(M / f'plan_{name}.npy'); hair = hair_meter()
    g = Generator(M / 'sg/model.safetensors'); age, gen = [V.from_pretrained(M / d).eval() for d in ('age', 'gen')]
    with torch.inference_mode():
        for i in range(int(part), len(W), int(of)):
            if (D / f'{i:04}.npz').exists(): continue
            y = g(torch.tensor(W[i:i + 1])); s = F.interpolate(y, (224, 224), mode='bilinear', antialias=True) * 2 - 1
            p = torch.cat([age(s).logits.softmax(1), gen(s).logits.softmax(1)], 1)[0].numpy(); ok = adult_woman(p); c = np.full(3, np.nan)
            if ok:
                im = Image.fromarray((y[0].permute(1, 2, 0) * 255).round().byte().numpy()).resize((512, 512), Image.LANCZOS)
                im.save(D / f'{i:04}.jpg', quality=92); c = hair(np.array(im))
            np.savez(D / f'{i:04}.npz', w=W[i], p=p, ok=ok, c=c)

def pack():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    from PIL import Image
    from scipy.spatial import Delaunay
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(M / 'face.task')), output_face_blendshapes=True))
    reject = set((HERE / 'reject.txt').read_text().split()); P, T, W, files = [], [], [], []
    for f, x in done():
        if not x['ok'] or f'{f.parent.name[5:]}/{f.stem}' in reject or np.isnan(x['c'][0]): continue
        a = np.array(Image.open(f.with_suffix('.jpg'))); r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a))
        if len(r.face_landmarks) != 1: print('ohne Gesicht:', f); continue
        q = np.array([[l.x, l.y] for l in r.face_landmarks[0]])[:468]
        d = lambda i, j: np.linalg.norm(q[i] - q[j]); s = {c.category_name: c.score for c in r.face_blendshapes[0]}; width = d(234, 454)
        T.append([x['c'][0], x['c'][1], (s['mouthSmileLeft'] + s['mouthSmileRight']) / 2, d(10, 152) / width, (d(159, 145) + d(386, 374)) / width, (d(0, 13) + d(14, 17)) / width])
        P.append(q); W.append(x['w']); files.append(f.with_suffix('.jpg'))
    o = np.random.default_rng(0).permutation(len(files)); o = o[:len(o) // 4 * 4]; P, T, W, files = np.array(P)[o], np.array(T)[o], np.array(W)[o], [files[i] for i in o]
    T = np.clip((T - T.mean(0)) / T.std(0), -3, 3); U, S, _ = np.linalg.svd(W - W.mean(0), full_matrices=False)
    pc = U[:, :14] * S[:14]; V = np.hstack([T * .7, pc / pc[:, 0].std() * 1.2])  # Merkmale plus Latentraum (Typ, Stil)
    e = np.linspace(0, 1, 7); B = np.array([p for t in e for p in ((t, 0), (t, 1))] + [p for t in e[1:-1] for p in ((0, t), (1, t))])
    full = lambda q: np.vstack([q, B]); tri = Delaunay(full(P.mean(0))).simplices
    names = ['hair', 'red', 'smile', 'long', 'eyes', 'lips']; r3 = lambda a, n: a.round(n).ravel().tolist()
    for f in (OUT / 'faces').glob('*.jpg'): f.unlink()
    for s in range(0, len(files), 4):
        sheet = Image.new('RGB', (1024, 1024))
        for k in range(4): sheet.paste(Image.open(files[s + k]), (k % 2 * 512, k // 2 * 512))
        sheet.save(OUT / f'faces/{s // 4:03}.jpg', quality=85)
    rows = [json.dumps(dict(v=r3(V[k], 3), t=dict(zip(names, r3(T[k], 2))), p=r3(full(P[k]), 3)), separators=(',', ':')) for k in range(len(files))]
    (OUT / 'faces.json').write_text('[\n' + ',\n'.join(rows) + '\n]\n'); (OUT / 'triangles.json').write_text(json.dumps(tri.ravel().tolist(), separators=(',', ':')) + '\n')
    print(len(files), 'Gesichter')

{'plan': plan, 'render': render, 'pack': pack}[sys.argv[2]](*sys.argv[3:])
