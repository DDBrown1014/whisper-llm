"""Descriptive exact-repeat lengths, no model or transcript required."""


def repetition(seq):
    """Longest exact run of at least three whole blocks. Prefer shortest period on a tie."""
    x=list(seq)
    n=len(x)
    best=(0,0)
    tail=(0,0)
    for p in range(1,min(32,n//3)+1):
        for stop in range(3*p,n+1):
            word=x[stop-p:stop]
            begin=stop-p
            while begin>=p and word==x[begin-p:begin]:begin-=p
            k=stop-begin
            if k>=3*p:
                if k>best[0]:best=(k,p)
                if stop==n and k>tail[0]:tail=(k,p)
    return dict(length=n,anywhere=list(best),suffix=list(tail))
