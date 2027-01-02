"""Synthetic ternary ranking and fixed-fold accounting. The public data contain no weight coordinates."""
import collections
import numpy as np


def choose_smallest(score, number):
    """Ascending score, preserving flat index for exact ties."""
    x=np.asarray(score)
    assert x.ndim==1 and 0<=number<=len(x)
    if not number:return np.empty(0,np.int64)
    cut=np.partition(x,number-1)[number-1]
    better=np.flatnonzero(x<cut)
    matched=np.flatnonzero(x==cut)[:number-len(better)]
    chosen=np.r_[better,matched]
    assert len(chosen)==number
    return chosen[np.argsort(x[chosen],kind='stable')]

def plans135(codes,grads,large,small,seed,watch=lambda:None):
    """One joint ranking. Then exact quotas by projection, old code and new code."""
    assert len(codes)==len(grads) and 0<small<large
    rng=np.random.default_rng(seed)
    values=[];ids=[];layers=[]
    for k,(c,g) in enumerate(zip(codes,grads)):
        if k%8==0:watch()
        assert c.shape==g.shape and c.ndim==1 and np.isfinite(g).all()
        assert np.isin(c,(-1,0,1)).all()
        # Candidate costs. A nonzero code can only go to zero.
        cost=np.where(c==0,-np.abs(g),-c*g)
        p=choose_smallest(cost,min(large,len(c)))
        values.append(cost[p])
        layers.append(np.full(len(p),k,np.int32))
        ids.append(p)
    values=np.concatenate(values)
    idx=choose_smallest(values,large)
    assert values[idx[-1]]<0
    by=np.concatenate(layers)[idx]
    ix=np.concatenate(ids)[idx]
    best=[]
    for k,j in zip(by,ix):
        code=int(codes[k][j])
        dest=0 if code else (-1 if grads[k][j]>0 else 1)
        best.append((int(k),int(j),dest))
    # Keep the global G order also in R, so the first smaller prefix has
    # exactly the same layer and transition quotas as the small G treatment.
    opposite=[None]*large
    noise=[None]*large
    groups={}
    for t,(k,j,new) in enumerate(best):
        key=(k,int(codes[k][j]),new)
        groups.setdefault(key,[]).append(t)
    for k,(c,g) in enumerate(zip(codes,grads)):
        if k%8==0:watch()
        used=np.zeros(len(c),bool)
        used[ix[by==k]]=True
        for key in sorted(groups):
            layer,source,dest=key
            if k!=layer:continue
            n=len(groups[key])
            possible=np.flatnonzero((c==source)&(~used))
            expect=g[possible]*(dest-source)
            chosen=choose_smallest(-expect,n)
            assert (expect[chosen]>0).all(),('opposite',k,source,dest,n)
            loc=possible[chosen]
            for t,j in zip(groups[key],loc):
                opposite[t]=(k,int(j),dest)
            used[loc]=True
        for key in sorted(groups):
            layer,source,dest=key
            if k!=layer:continue
            n=len(groups[key])
            possible=np.flatnonzero((c==source)&(~used))
            assert len(possible)>=n
            loc=rng.choice(possible,size=n,replace=False)
            for t,j in zip(groups[key],loc):noise[t]=(k,int(j),dest)
            used[loc]=True
    assert len({(k,i) for p in (best,opposite,noise) for k,i,_ in p})==large*3
    arms={'G':best,'R':opposite,'N':noise,'Gsmall':best[:small],'Rsmall':opposite[:small]}
    costs={};severity={};counts={}
    for tag,p in arms.items():
        def inspect_changes(p):
            for k,j,new in p:
                old=int(codes[k][j])
                assert abs(new-old)==1 and new in (-1,0,1)
                yield k,old,new,float(grads[k][j])*(new-old)
        record=list(inspect_changes(p))
        vals=np.array([v for _,_,_,v in record])
        if tag.startswith('G'):assert np.all(vals<0)
        if tag.startswith('R'):assert np.all(vals>0)
        costs[tag]=float(vals.sum())
        counts[tag]=collections.Counter((k,a,b) for k,a,b,v in record)
        if tag.startswith('G'):
            layer=np.bincount([k for k,_,_ in p],minlength=len(codes))
            severity[tag]=dict(per_layer=layer.astype(int).tolist(),layers=int(np.count_nonzero(layer)),
                max_layer=int(layer.max()),effective=float(layer.sum()**2/(layer@layer)),
                top_two=int(np.sort(layer)[-2:].sum()),
                transitions=[sum(a==i and b==j for _,a,b,_ in record)
                             for i,j in [(-1,0),(0,-1),(0,1),(1,0)]])
    assert counts['G']==counts['R']==counts['N']
    assert counts['Gsmall']==counts['Rsmall']
    assert abs(costs['G']-values[idx].sum(dtype=np.float64))<1.e-7*max(1.,abs(costs['G']))
    return arms,dict(proxies=costs,concentration=severity,matching=True,mutually_exclusive=True)

def contrasts135(x):
    return np.stack([x[...,a]-x[...,b] for a,b in [(1,0),(2,0),(3,0),(1,3),(1,2),(4,0),(5,0),(4,5)]],-1)

def summary135(raw,seed=135041):
    # fold, arm, source, utterance, (CE sum, wrong, tokens)
    x=np.asarray(raw)
    assert x.shape==(2,6,3,768,3) and np.isfinite(x).all() and x.min()>=0
    assert np.all(x[...,2]>0) and np.array_equal(x[...,2],np.broadcast_to(x[:,:1,...,2],x.shape[:-1]))
    assert np.all(x[...,1]<=x[...,2])
    y=x[...,0]/x[...,2]
    means=y.mean(-1)
    rates=means@np.array([.25,.25,.5])
    joint=rates.mean(0)
    rows=[]
    for i,tag in enumerate(('base','G','R','N','Gsmall','Rsmall')):
        rows.append(dict(tag=tag,means=means[:,i].mean(0).tolist(),halves=means[:,i].tolist(),
                         weighted=float(joint[i]),losses_by_half=rates[:,i].tolist(),
                         wrong=x[:,i,...,1].sum((0,2)).astype(int).tolist(),
                         tokens=x[:,i,...,2].sum((0,2)).astype(int).tolist()))
    rng=np.random.default_rng(seed)
    all_values=np.zeros((8000,6))
    for f in range(2):
        for j,z in enumerate((y[f,:,0],y[f,:,1],*np.split(y[f,:,2],3,axis=-1))):
            weight=(.25 if j<2 else 1./6)*.5
            a=z.T.copy()
            for offset in range(0,8000,64):
                sub=rng.integers(0,len(a),(64,len(a)))
                all_values[offset:offset+64]+=weight*a[sub].mean(1)
    ci=np.quantile(contrasts135(all_values),[.025,.975],axis=0).T
    d=contrasts135(joint)
    checks=dict(benefit=bool(d[0]<=-.004),negative=bool(ci[0,1]<0),
                groups=bool((means[:,1].mean(0)<=means[:,0].mean(0)).all()),random=bool(ci[3,1]<0))
    return dict(table=rows,checks=checks,passed=all(checks.values()),
                contrasts=['G-base','R-base','N-base','G-N','G-R','g-base','r-base','g-r'],
                delta=d.tolist(),ci=ci.tolist(),fold_deltas=contrasts135(rates).tolist(),seed=int(seed),draws=8000)

def strength135(codes,grads,arms,shape):
    stats={}
    for tag,plan in arms.items():
        rows=collections.Counter()
        columns=collections.Counter()
        tot=0.
        for layer,index,new in plan:
            n,m=shape[layer]
            assert len(codes[layer])==n*m and 0<=index<n*m
            delta=new-int(codes[layer][index])
            assert abs(delta)==1 and -1<=new<=1
            tot+=float(grads[layer][index])*delta
            rows[layer,index//m]+=1
            columns[layer,index%m]+=1
        def detail(c,i):
            top,num=c.most_common(1)[0]
            return dict(used=len(c),peak=num,width=shape[top[0]][i],layer=top[0]+1,
                        fraction=max(v/shape[k][i] for (k,_),v in c.items()),
                        effective=len(plan)**2/sum(n**2 for n in c.values()))
        stats[tag]=dict(n=len(plan),proxy=tot,rows=detail(rows,1),cols=detail(columns,0))
    return stats

def compare135(sources):
    (c1,g1,a,sh1),(c2,g2,b,sh2)=sources
    assert len(c1)==len(c2)==len(sh1)==len(sh2) and sh1==sh2
    assert all(np.array_equal(x,y) for x,y in zip(c1,c2))
    scores=[strength135(c1,g1,a,sh1),strength135(c1,g2,b,sh1)]
    other=[strength135(c1,g2,a,sh1),strength135(c1,g1,b,sh1)]
    areas={}
    for tag in a:
        x,y=({(k,j):new for k,j,new in d[tag]} for d in (a,b))
        common=x.keys()&y.keys()
        areas[tag]=dict(common=len(common),agree=sum(x[q]==y[q] for q in common))
        for f,v in enumerate(scores):
            val=other[f][tag]
            assert val['rows']==v[tag]['rows'] and val['cols']==v[tag]['cols']
            v[tag]['other']=val['proxy']
            v[tag]['signed_ratio']=val['proxy']/v[tag]['proxy'] if v[tag]['proxy']!=0 else None
    return dict(intersection=areas,folds=scores)

def concentration135(plan,shape):
    nrow=sum(x for x,_ in shape)
    ncol=sum(y for _,y in shape)
    assert nrow>=100 and ncol>=100
    cols=collections.Counter()
    rows=collections.Counter()
    residues=[0]*128
    for k,j,v in plan:
        x,y=shape[k]
        assert 0<=j<x*y and v in (-1,0,1)
        r,c=divmod(j,y)
        cols[k,c]+=1
        rows[k,r]+=1
        residues[c%128]+=1
    def get(counter,n):
        top=n//100
        used=len(counter)
        return dict(total=n,count=top,used=used,top=sum(k for _,k in counter.most_common(top)))
    def peak_fraction(counter,axis):
        ratio,k,n=max((v/shape[k][axis],k,v) for (k,_),v in counter.items())
        return dict(layer=k+1,denominator=shape[k][axis],numerator=n,fraction=ratio)
    return dict(n=len(plan),rows=get(rows,nrow),cols=get(cols,ncol),residues=residues,
                peak_rows=peak_fraction(rows,1),peak_cols=peak_fraction(cols,0))
