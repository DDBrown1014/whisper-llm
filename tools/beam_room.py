"""Source summaries for four predictions, without access to speech or a model."""
import numpy as np


def analyze_beams(paths,truth,errors,raw,ended):
    """paths are hashable normalized sequences, best deployment rank first."""
    assert len(paths)==4 and len(errors)==4 and len(ended)==4 and truth>0
    a=np.asarray(raw,np.float64)
    assert a.shape==(4,) and np.isfinite(a).all() and (a<=0).all()
    assert all(0<=w and int(w)==w for w in errors)
    grouped={}
    for path,w,score in zip(paths,errors,a):
        if path in grouped:
            assert grouped[path][0]==w
            grouped[path][1]=float(np.logaddexp(grouped[path][1],score))
        else:
            grouped[path]=[w,float(score)]
    u=np.array(list(grouped.values()),dtype=np.float64)
    lp=u[:,1]
    p=np.exp(lp-lp.max())
    p/=p.sum()
    z=u[:,0]/truth
    var=float(p@((z-p@z)**2))
    ties=0
    good=0.
    pairs=0
    for j in range(len(u)):
        for k in range(j):
            val=(lp[j]-lp[k])*(z[k]-z[j])
            good+=1. if val>0 else (.5 if val==0 else 0.)
            ties+=int(val==0)
            pairs+=1
    return dict(den=int(truth),edits=[int(errors[0]),int(errors[np.argmax(a)]),int(u[np.argmax(lp),0]),int(min(errors))],
                unique=len(p),p=float(p.max()),variance=var,order=good/pairs if pairs else None,ties=ties,pairs=pairs,
                caps=[int(not ended[0]),int(not all(ended)),sum(int(not e) for e in ended)],
                informative=int(len(set(errors))>1))

def summarize_beams(data):
    """Source-level paired units. No pooling of percentages for the three gates."""
    assert list(data)==['tw','iv','en','cv','lib']
    report={}
    for key,rows in data.items():
        n=len(rows)
        total=sum(r['den'] for r in rows)
        edits=np.asarray([x['edits'] for x in rows],np.int64)
        v=np.array([r['variance'] for r in rows])
        assert total>0 and edits.shape==(n,4) and (edits[:,-1,None]<=edits).all()
        assert (v>=0).all() and np.isfinite(v).all()
        effective=float(v.sum()**2/(v@v)) if v.max()>0 else 0.
        med=float(np.median([r['p'] for r in rows]))
        counts=edits.sum(0)
        gap=int(counts[0]-counts[3])
        available=[r['order'] for r in rows if r['order'] is not None]
        report[key]=dict(n=n,den=total,edits=counts.tolist(),pct=(counts*100./total).tolist(),
                         gap=gap,gap_pp=float(100.*gap/total),has_better=int((edits[:,0]>edits[:,3]).sum()),
                         unique_hist=np.bincount([r['unique'] for r in rows],minlength=5)[1:].tolist(),
                         cap_counts=np.sum([r['caps'] for r in rows],axis=0).tolist(),
                         informative=sum(x['informative'] for x in rows),pmax_median=med,
                         pairs=sum(x['pairs'] for x in rows),ties=sum(x['ties'] for x in rows),
                         order=float(np.mean(available)) if available else None,order_clips=len(available),
                         total_variance=float(v.sum()),neff=effective,fraction=effective/n,
                         room=bool(100*gap>=total),signal=bool(10*effective>=n and med<.95))
    all_v=sum(x['total_variance'] for x in report.values())
    for x in report.values():
        x['share']=x['total_variance']/all_v if all_v else None
    yes1=all(report[k]['room'] for k in ('tw','en','cv'))
    yes2=all(report[k]['signal'] for k in ('tw','en','cv'))
    return dict(sources=report,room=yes1,signal=yes2 if yes1 else None,teacher_allowed=yes1 and yes2)

def teacher_stats(data,seed=136041):
    rng=np.random.default_rng(seed)
    group={}
    draws=np.zeros((8000,3),dtype=np.int64)
    combined=np.zeros(3,dtype=np.int64)
    for key,rows in data.items():
        x=np.array(rows,dtype=np.int64)
        assert x.ndim==2 and x.shape[1]==3 and (x>=0).all() and x[:,2].min()>0
        head,teacher,length=(int(t) for t in x.sum(0))
        group[key]=dict(edits=[head,teacher],units=length,delta_pp=100*(teacher-head)/length)
        if key not in ('en','cv'):continue
        combined+=x.sum(0)
        for offset in range(0,8000,64):
            sub=rng.integers(0,len(x),(64,len(x)))
            draws[offset:offset+64]+=x[sub].sum(1)
    a,b,n=map(int,combined)
    assert n>0
    ci=np.quantile(100*(draws[:,1]-draws[:,0])/draws[:,2],[.025,.975]).tolist()
    return dict(per_source=group,edits=[a,b],units=n,delta_pp=100*(b-a)/n,ci95_pp=ci,
                seed=seed,draws=8000,passed=bool(1000*(b-a)<=-3*n and ci[1]<0))
