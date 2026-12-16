"""Stress test: several targets share the same 16 human answers."""
import study as s
from study import np, decide
import sys, csv


def shared(b, w, votes, policy):
    # Each row has its own certificate. A known vote is free for every target.
    center = b.copy()
    remaining = abs(w)
    chosen = []
    while True:
        r = remaining.sum(1)
        live = (center < r) & (center >= -r)
        if not live.any():
            return chosen, center >= 0
        if policy == 'serial':
            j = remaining[live][0].argmax()
        elif policy == 'mass':
            j = remaining[live].sum(0).argmax()
        elif policy == 'fraction':
            j = (remaining[live]/r[live,None]).sum(0).argmax()
        elif policy == 'random':
            j = len(chosen)
        else:
            raise ValueError(policy)
        chosen.append(int(j))
        center += w[:,j]*int(votes(j))
        remaining[:,j] = 0


def run(name,path):
    table = s.data(name,path)
    with open('reuse-'+name+'.csv','w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed','model','targets','order','users','mean_asks','all16_rate','accuracy'])
        for seed in range(3):
            rng = np.random.default_rng(seed)
            ref, _, test = np.split(rng.permutation(len(table)),[len(table)//2,3*len(table)//4])
            test = [i for i in test if np.count_nonzero(table[i])>=24]
            a = table[ref]
            mask = abs(a)
            mean = (a.sum(0)+2)/(mask.sum(0)+10)
            residual = a-mask*mean
            count = mask.T @ mask
            affinity = (residual.T @ residual)/(count+10)
            rng = np.random.default_rng(200+seed)
            picks = np.array([rng.choice(np.flatnonzero(table[i]),24,replace=False) for i in test])
            t = picks[:,:8].reshape(-1,1)
            p = picks[:,8:].repeat(8,axis=0)
            x = np.stack([mean[p],mean[t]+np.zeros_like(mean[p]),affinity[t,p]*4,
                          np.log1p(count[t,p])/4,abs(mean[p]),np.ones_like(mean[p])],-1)
            labels = table[np.array(test)[:,None],picks]
            for mode in ['dense','robust10','robust30']:
                with np.load(f'{name}-{seed}-{mode}.npz') as model:
                    _, w, b = s.forward([model[k] for k in model.files],x.astype(float),mean[t[:,0]].astype(float))
                w = np.rint(w*1e6).astype(int).reshape(-1,8,16)
                b = np.rint(b*1e6).astype(int).reshape(-1,8)
                for n in [1,4,8]:
                    for policy in ['serial','mass','fraction','random']:
                        costs,acc = [],[]
                        for B,W,row in zip(b[:,:n],w[:,:n],labels):
                            trace, result = shared(B,W,row[8:].__getitem__,policy)
                            assert len(set(trace)) == len(trace)
                            assert np.array_equal(result,B+W@row[8:]>=0)
                            costs.append(len(trace))
                            acc.append((result==(row[:n]>0)).mean())
                        out.writerow([seed,mode,n,policy,len(test),np.mean(costs),np.mean(np.array(costs)==16),np.mean(acc)])


if __name__ == '__main__':
    run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
