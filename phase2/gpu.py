"""Phase 2 GPU side: Qwen2.5-0.5B-Instruct on GSM8K.

    python gpu.py gen     # sample 8 answers per prompt at T=1 (+ base greedy on test)
    python gpu.py feats   # sequence log-probs and per-answer adapter gradients
    python gpu.py evalt THETA.json   # greedy GSM8K test accuracy with adapters applied

The adapter is K-dimensional by construction: for every decoder layer l,
    down_proj(x) += sum_k theta_k * (x . v_lk) * u_lk
with fixed random unit vectors u_lk, v_lk (seed 1234). theta is shared by
all layers. Its gradient at theta = 0 is the feature vector g(x, a) that the
CPU learners see, so a learned theta can be loaded straight back into the
model (bitcut/realworld.py maps it to model units).
"""
import json, math, os, re, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
KMAX = 64
A = 8
N_TRAIN = 4608           # 4096 query pool + 512 validation
OUT = Path(os.environ.get("OUT", "/workspace/out"))
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
MAX_NEW = 400
BASIS = os.environ.get("BASIS", "random")   # "data" = Phase 3 basis from `dirs`
N_POOL = 4096


# ---------------------------------------------------------------- verifier
def gold_of(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def _num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\(text|mathrm|textbf)\{[^}]*\}", "", s)
    s = s.strip().rstrip(".")
    m = re.search(r"-?\d+(\.\d+)?(/\d+)?", s)
    if not m:
        return None
    t = m.group(0)
    try:
        if "/" in t:
            a, b = t.split("/")
            return float(a) / float(b)
        return float(t)
    except Exception:
        return None


def extract(text):
    """Last \\boxed{...} content; else the last number in the text."""
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        return _num(text[i + 7:j - 1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return _num(nums[-1]) if nums else None


def is_correct(text, gold):
    v, g = extract(text), _num(gold)
    return int(v is not None and g is not None and abs(v - g) < 1e-6 * max(1.0, abs(g)))


# ----------------------------------------------------------------- adapter
class KAdapter(torch.nn.Module):
    def __init__(self, base, l, K, theta_ref):
        super().__init__()
        self.base, self.theta_ref = base, theta_ref
        if BASIS == "data":                            # Phase 3: directions from `dirs`
            b = torch.load(OUT / "basis.pt")
            v, u = b["V"][l].float(), b["U"][l].float() * b["A"][l].float()[None, :]
            self.register_buffer("v", v[:, :K].contiguous())
            self.register_buffer("u", u[:, :K].contiguous())
            return
        g = torch.Generator().manual_seed(1234 + l)
        v = torch.randn(base.in_features, KMAX, generator=g)
        u = torch.randn(base.out_features, KMAX, generator=g)
        self.register_buffer("v", (v / v.norm(dim=0))[:, :K].contiguous())
        self.register_buffer("u", (u / u.norm(dim=0))[:, :K].contiguous())

    def forward(self, x):
        y = self.base(x)
        th = self.theta_ref[0]
        if th is None:
            return y
        h = x.float() @ self.v                         # (B, T, K)
        h = h * (th[:, None, :] if th.dim() == 2 else th)
        return y + (h @ self.u.T).to(y.dtype)


def load(K=KMAX):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    ref = [None]
    for l, layer in enumerate(model.model.layers):
        layer.mlp.down_proj = KAdapter(layer.mlp.down_proj, l, K, ref).cuda()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model, ref


def prompt_text(tok, q):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)


def data():
    from datasets import load_dataset
    tr = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(N_TRAIN))
    te = load_dataset("openai/gsm8k", "main", split="test")
    rows = [("train", i, r["question"], gold_of(r["answer"])) for i, r in enumerate(tr)]
    rows += [("test", i, r["question"], gold_of(r["answer"])) for i, r in enumerate(te)]
    return rows


def generate(tok, model, prompts, n, sample, bs):
    tok.padding_side = "left"
    outs = []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to("cuda")
        kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=MAX_NEW, num_return_sequences=n, repetition_penalty=1.0,
                               pad_token_id=tok.pad_token_id, **kw)
        o = o[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(o, skip_special_tokens=True)
        print(f"gen {s + bs}/{len(prompts)} {time.strftime('%X')}", flush=True)
    return outs


def cmd_gen():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tok, model, ref = load()
    rows = data()
    prompts = [prompt_text(tok, q) for _, _, q, _ in rows]
    test_ix = [i for i, r in enumerate(rows) if r[0] == "test"]
    greedy = generate(tok, model, [prompts[i] for i in test_ix], 1, False, 128)
    with open(OUT / "base_greedy.jsonl", "w") as f:
        for i, t in zip(test_ix, greedy):
            f.write(json.dumps(dict(idx=rows[i][1], text=t, correct=is_correct(t, rows[i][3]))) + "\n")
    samples = generate(tok, model, prompts, A, True, 64)
    with open(OUT / "cands.jsonl", "w") as f:
        for i, r in enumerate(rows):
            texts = samples[i * A:(i + 1) * A]
            f.write(json.dumps(dict(split=r[0], idx=r[1], gold=r[3], prompt=prompts[i], texts=texts,
                                    correct=[is_correct(t, r[3]) for t in texts])) + "\n")


def cmd_feats(bs=8):
    import numpy as np
    tok, model, ref = load()
    tok.padding_side = "right"
    rows = [json.loads(l) for l in open(OUT / "cands.jsonl")]
    pairs = [(r["prompt"], t) for r in rows for t in r["texts"]]
    N = len(rows)
    Bsum = np.zeros(N * A, np.float32); L = np.zeros(N * A, np.int32)
    G = np.zeros((N * A, KMAX), np.float32)
    eos = tok.eos_token or "<|im_end|>"
    for s in range(0, len(pairs), bs):
        chunk = pairs[s:s + bs]
        p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p, _ in chunk]
        c_ids = [tok(c + eos, add_special_tokens=False)["input_ids"] for _, c in chunk]
        T = max(len(a) + len(b) for a, b in zip(p_ids, c_ids))
        ids = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids); lab = torch.zeros_like(ids, dtype=torch.bool)
        for j, (a, b) in enumerate(zip(p_ids, c_ids)):
            ids[j, :len(a) + len(b)] = torch.tensor(a + b)
            mask[j, :len(a) + len(b)] = 1
            lab[j, len(a):len(a) + len(b)] = True
        ids, mask, lab = ids.cuda(), mask.cuda(), lab.cuda()
        theta = torch.zeros(len(chunk), KMAX, device="cuda", requires_grad=True)
        ref[0] = theta
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
        lp = (lp * lab[:, 1:]).sum(1)
        (g,) = torch.autograd.grad(lp.sum(), theta)
        ref[0] = None
        Bsum[s:s + len(chunk)] = lp.detach().cpu().numpy()
        L[s:s + len(chunk)] = lab.sum(1).cpu().numpy()
        G[s:s + len(chunk)] = g.cpu().numpy()
        if (s // bs) % 200 == 0:
            print(f"feats {s}/{len(pairs)} {time.strftime('%X')}", flush=True)
    y = np.array([c for r in rows for c in r["correct"]], np.int8)
    split = np.array([r["split"] == "test" for r in rows], np.int8)
    np.savez_compressed(OUT / "feats.npz", Bsum=Bsum.reshape(N, A), L=L.reshape(N, A),
                        G=G.reshape(N, A, KMAX).astype(np.float32), y=y.reshape(N, A), test=split,
                        idx=np.array([r["idx"] for r in rows]))
    print("feats done", flush=True)


def _batch(tok, chunk, eos):
    p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p, _ in chunk]
    c_ids = [tok(c + eos, add_special_tokens=False)["input_ids"] for _, c in chunk]
    T = max(len(a) + len(b) for a, b in zip(p_ids, c_ids))
    ids = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids); lab = torch.zeros_like(ids, dtype=torch.bool)
    for j, (a, b) in enumerate(zip(p_ids, c_ids)):
        ids[j, :len(a) + len(b)] = torch.tensor(a + b)
        mask[j, :len(a) + len(b)] = 1
        lab[j, len(a):len(a) + len(b)] = True
    return ids.cuda(), mask.cuda(), lab.cuda()


def cmd_dirs():
    """Phase 3 basis (PREREGISTRATION.md): per layer, the contrast gradient of
    mean log-prob (correct minus wrong answers) on the 512 validation prompts
    only, then its top singular directions."""
    global BASIS
    BASIS = "random"                                   # adapter off while building
    tok, model, ref = load()
    tok.padding_side = "right"
    eos = tok.eos_token or "<|im_end|>"
    Ws = [layer.mlp.down_proj.base.weight for layer in model.model.layers]
    for w in Ws:
        w.requires_grad_(True)
    acc = [torch.zeros(w.shape, dtype=torch.float32, device="cuda") for w in Ws]
    rows = [json.loads(l) for l in open(OUT / "cands.jsonl")]
    val = [r for r in rows if r["split"] == "train" and N_POOL <= r["idx"] < N_TRAIN]
    used = 0
    for n, r in enumerate(val):
        y = r["correct"]
        nc = sum(y)
        if nc == 0 or nc == A:
            continue
        c = torch.tensor([1.0 / nc if v else -1.0 / (A - nc) for v in y], device="cuda")
        ids, mask, lab = _batch(tok, [(r["prompt"], t) for t in r["texts"]], eos)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
        meanlp = (lp * lab[:, 1:]).sum(1) / lab[:, 1:].sum(1).clamp(min=1)
        (meanlp * c).sum().backward()
        for a, w in zip(acc, Ws):
            a += w.grad.float(); w.grad = None
        used += 1
        if n % 64 == 0:
            print(f"dirs {n}/{len(val)} used {used} {time.strftime('%X')}", flush=True)
    U, V, S = [], [], []
    for a in acc:
        u, s, vh = torch.linalg.svd(a, full_matrices=False)
        U.append(u[:, :KMAX].cpu()); S.append(s[:KMAX].cpu()); V.append(vh[:KMAX].T.contiguous().cpu())
    smax = max(float(s[0]) for s in S)
    torch.save(dict(U=U, V=V, A=[s / smax for s in S], S=S, used=used), OUT / "basis.pt")
    info = dict(val_prompts=len(val), mixed_prompts_used=used, smax=smax,
                top1_by_layer=[round(float(s[0]) / smax, 4) for s in S],
                energy_top8=[round(float((s[:8] ** 2).sum() / (s ** 2).sum()), 4) for s in S],
                energy_top64=[round(float((s[:64] ** 2).sum() / (s ** 2).sum()), 4) for s in S])
    (OUT / "basis_info.json").write_text(json.dumps(info))
    print("dirs done", json.dumps(info)[:300], flush=True)


def cmd_evalt(path):
    """Greedy test accuracy for each named adapter in a JSON file {name: [theta...]}."""
    tok, model, ref = load()
    rows = [r for r in data() if r[0] == "test"]
    prompts = [prompt_text(tok, q) for _, _, q, _ in rows]
    specs = json.loads(Path(path).read_text())
    res = {}
    for name, th in specs.items():
        t = torch.tensor(th, dtype=torch.float32, device="cuda")
        t = torch.nn.functional.pad(t, (0, KMAX - len(th))) if len(th) < KMAX else t
        ref[0] = t if any(abs(x) > 0 for x in th) else None
        outs = generate(tok, model, prompts, 1, False, 128)
        corr = [is_correct(o, r[3]) for o, r in zip(outs, rows)]
        res[name] = corr
        print(name, sum(corr) / len(corr), flush=True)
        (OUT / "evalt.json").write_text(json.dumps(res))
    ref[0] = None


def cmd_klcap(path, delta=float(os.environ.get("KL_CAP", "0.02"))):
    """Bounded merge (label-free): for each named adapter, shrink it by the
    largest factor in a fixed grid whose mean per-token KL(base || adapted)
    on 64 validation prompts' own sampled answers stays <= delta nats, then
    report greedy test accuracy. Uses no labels. Writes OUT/klcap.json."""
    tok, model, ref = load()
    tok.padding_side = "right"
    eos = tok.eos_token or "<|im_end|>"
    rows = [json.loads(l) for l in open(OUT / "cands.jsonl")]
    val = [r for r in rows if r["split"] == "train" and N_POOL <= r["idx"] < N_TRAIN][:64]
    pairs = [(r["prompt"], r["texts"][0]) for r in val]

    def kl(t):
        tot, n = 0.0, 0
        for s in range(0, len(pairs), 8):
            ids, mask, lab = _batch(tok, pairs[s:s + 8], eos)
            with torch.no_grad():
                ref[0] = None
                lb = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
                ref[0] = t
                la = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
            k = (lb.exp() * (lb - la)).sum(-1) * lab[:, 1:]
            tot += float(k.sum()); n += int(lab[:, 1:].sum())
        ref[0] = None
        return tot / max(n, 1)

    specs = json.loads(Path(path).read_text())
    test = [r for r in data() if r[0] == "test"]
    prompts = [prompt_text(tok, q) for _, _, q, _ in test]
    res = {}
    for name, th in specs.items():
        t0 = torch.tensor(th, dtype=torch.float32, device="cuda")
        t0 = torch.nn.functional.pad(t0, (0, KMAX - len(th))) if len(th) < KMAX else t0
        alpha, k_at = 0.0, 0.0
        for a in [1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.0025, 0.001]:
            k = kl(a * t0)
            if k <= delta:
                alpha, k_at = a, k
                break
        ref[0] = alpha * t0 if alpha > 0 else None
        outs = generate(tok, model, prompts, 1, False, 128)
        ref[0] = None
        corr = [is_correct(o, r[3]) for o, r in zip(outs, test)]
        res[name] = dict(alpha=alpha, kl=k_at, delta=delta, correct=corr, acc=sum(corr) / len(corr))
        print(name, alpha, k_at, res[name]["acc"], flush=True)
        (OUT / "klcap.json").write_text(json.dumps(res))


if __name__ == "__main__":
    {"gen": cmd_gen, "dirs": cmd_dirs, "feats": cmd_feats, "evalt": lambda: cmd_evalt(sys.argv[2]),
     "klcap": lambda: cmd_klcap(sys.argv[2])}[sys.argv[1]]()
