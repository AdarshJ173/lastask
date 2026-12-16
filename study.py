"""Offline research benchmark. No target-user ratings enter the coefficient net."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse, hashlib, io, zipfile, urllib.request, csv
from pathlib import Path
import numpy as np
from lastask import decide


def data(name, path):
    big = name == "1m"
    if path:
        raw = Path(path).read_bytes()
    else:
        url = "https://files.grouplens.org/datasets/movielens/"
        raw = urllib.request.urlopen(url + ("ml-1m.zip" if big else "ml-100k/u.data"), timeout=90).read()
        if big:
            raw = zipfile.ZipFile(io.BytesIO(raw)).read("ml-1m/ratings.dat")
    expected = ("506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f"
                if big else "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected dataset checksum")
    u, m, r = np.loadtxt(io.BytesIO(raw.replace(b"::", b" ")), dtype=int, usecols=(0,1,2)).T
    table = np.zeros((u.max(), m.max()), np.float32)
    table[u-1, m-1] = np.where(r >= 4, 1, -1)
    return table


def features(table, seed):
    rng = np.random.default_rng(seed)
    ref, train, test = np.split(rng.permutation(len(table)), [len(table)//2, 3*len(table)//4])
    a = table[ref]
    mask = abs(a)
    mean = (a.sum(0)+2)/(mask.sum(0)+10)
    residual = a-mask*mean
    count = mask.T @ mask
    affinity = (residual.T @ residual)/(count+10)
    def episodes(users, repeats):
        ids = np.repeat(users, repeats)
        picks = np.array([rng.choice(np.flatnonzero(table[i]),17,replace=False) for i in ids])
        t, p = picks[:, :1], picks[:, 1:]
        # Only movie identities and independent reference statistics.
        x = np.stack([mean[p], mean[t]+np.zeros_like(mean[p]), affinity[t,p]*4,
                      np.log1p(count[t,p])/4, np.abs(mean[p]), np.ones_like(mean[p])], -1)
        y = table[ids[:,None],p]
        return x.astype(float), mean[t[:,0]].astype(float), y, table[ids,t[:,0]], ids
    return episodes(train, 14), episodes(test, 8)


def forward(params, x, prior):
    a, v, b = params
    h = np.tanh(x @ a)
    return h, h @ v, b[0]*prior+b[1]


def fit(batch, seed, strength):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0,.45,(6,12)),rng.normal(0,.035,12),np.array([2.,0.])]
    mom, var = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for step in range(1, 801):
        ix = rng.integers(len(batch[0]),size=128)
        x, prior, y, z = [q[ix] for q in batch[:4]]
        h, w, bias = forward(params,x,prior)
        score = bias+(w*y).sum(1)
        db = -z/(1+np.exp(z*score))
        dw = db[:,None]*y
        # Robust logistic loss on the least favorable completion after k questions.
        k = 4+(step%9)
        if strength:
            keep = np.argsort(np.argsort(-abs(w),axis=1),axis=1)<k
            worst = z*bias+np.where(keep,z[:,None]*y*w,-abs(w)).sum(1)
            g = -strength/(1+np.exp(worst))
            dw += g[:,None]*np.where(keep,z[:,None]*y,-np.sign(w))
            db += g*z
        dh = dw[:,:,None]*params[1]*(1-h*h)
        grads = [x.reshape(-1,6).T @ dh.reshape(-1,12),
                 h.reshape(-1,12).T @ dw.ravel(), np.array([db@prior,db.sum()])]
        for j, grad in enumerate(grads):
            grad = grad/len(ix)
            mom[j] = .9*mom[j]+.1*grad
            var[j] = .999*var[j]+.001*grad**2
            params[j] -= (.009 if step<650 else .002)*mom[j]/(1-.9**step)/(np.sqrt(var[j]/(1-.999**step))+1e-8)
    return params


def evaluate(batch, params, mode, seed):
    x, prior, y, z, users = batch
    _, w, b = forward(params,x,prior)
    w, b = np.rint(w*1000000).astype(int), np.rint(b*1000000).astype(int)
    if mode == 'prior':
        w[:] = 0
        b = np.rint(prior*1000000).astype(int)
    if mode.startswith('prune'):
        w[np.argsort(np.argsort(-abs(w),axis=1),axis=1)>=int(mode[5:])] = 0
    if mode.startswith('shrink'):
        w = np.rint(w*float(mode[6:])).astype(int)
    votes = w*y.astype(int)
    full = (b+votes.sum(1)>=0)
    def costs(order):
        s = b[:,None]+np.cumsum(np.take_along_axis(votes,order,1),1)
        r = abs(w).sum(1)[:,None]-np.cumsum(np.take_along_axis(abs(w),order,1),1)
        done = (s>=r)|(s < -r)
        initial = (b>=abs(w).sum(1))|(b < -abs(w).sum(1))
        return np.where(initial,0,1+done.argmax(1))
    order = np.argsort(-abs(w),axis=1,kind="stable")
    cost = costs(order)
    random = costs(np.broadcast_to(np.arange(16),w.shape))
    oracle = costs(np.argsort(-votes*np.where(full,1,-1)[:,None],axis=1))
    assert np.all(oracle<=cost)
    short = b+np.take_along_axis(votes,order[:,:8],1).sum(1)>=0
    for i in range(len(y)):
        proof = decide(b[i],w[i],lambda j:int(y[i,j]))
        assert len(proof['asked'])==cost[i] and (proof['decision']==1)==full[i]
        assert proof['lower']>=0 or proof['upper']<0
    stats = np.stack([full==(z>0),cost,random,oracle,cost==0,cost==16,short!=full,
                      short==(z>0),full!=(prior>=0),full,z>0],axis=1)
    print(mode, np.round(stats.mean(0),4),flush=True)
    for uid,row in zip(users[::8],stats.reshape(-1,8,stats.shape[1]).mean(1)):
        yield [seed,mode,uid,*row]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["100k","1m"])
    ap.add_argument("--path")
    ap.add_argument("--seeds",type=int,default=3)
    args = ap.parse_args()
    table = data(args.name,args.path)
    with open(args.name+'.csv','w',newline='') as f:
        out = csv.writer(f)
        out.writerow("seed mode row accuracy asks random hindsight zero all fixed8_disagree fixed8_accuracy changed positive truth".split())
        for seed in range(args.seeds):
            train,test = features(table,seed)
            for strength,mode in [(0,'dense'),(.1,'robust10'),(.3,'robust30')]:
                model = fit(train,seed,strength)
                np.savez(f'{args.name}-{seed}-{mode}.npz',*model)
                modes = [mode] if strength else ['prior',mode,'prune8','prune12','shrink0.5','shrink0.75']
                for label in modes:
                    out.writerows(evaluate(test,model,label,seed))
