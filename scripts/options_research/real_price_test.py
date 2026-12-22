import sys,glob,os,bisect,numpy as np,pandas as pd
from trading_bot.research.regimes import market_type
I,GR,mode=sys.argv[1:4]
m=pd.read_csv(I+'/NIFTY_1m.csv',index_col=0,parse_dates=True); v=pd.read_csv(I+'/INDIAVIX_1m.csv',index_col=0,parse_dates=True).close; v=v[(v>5)&(v<100)]
sc=m.close; days=sorted(set(sc.index.normalize())); pos={d:i for i,d in enumerate(days)}; dc=sc.groupby(sc.index.normalize()).last(); reg=market_type(dc).shift(1)
settle=sc[(sc.index.hour==15)&(sc.index.minute<30)].groupby(lambda t:t.normalize()).mean()
E=[pd.Timestamp(os.path.basename(f)[:10]) for f in sorted(glob.glob(GR+'/*.npz'))]; E=[e for e in E if e in pos]
mn=lambda ts:int(ts.value//60_000_000_000) if ts.unit=='ns' else int(ts.timestamp()//60)
class Q:
    def __init__(s,e):
        z=np.load(f'{GR}/{e.date()}.npz'); s.T,s.K,s.G=z['T'],z['K'],z['G']; s.p={int(t):i for i,t in enumerate(s.T)}; s.k={int(k):i for i,k in enumerate(s.K)}
    def px(s,ts,k,put,back=5):
        i=s.p.get(mn(ts)); j=s.k.get(int(k))
        if i is None or j is None: return None
        a=s.G[max(0,i-back):i+1,j,int(put)]; a=a[np.isfinite(a)]; return float(a[-1]) if len(a) else None
def fee(p,q): return 20*1.18/65+p*(.00035*1.18+(.0015 if q<0 else .00003))      # per unit; q=-1 sell
def legs_open(Qe,ts,L,sl):
    """L: (strike,put,qty). returns cash per unit or None"""
    c=0
    for k,p,q in L:
        x=Qe.px(ts,k,p)
        if x is None: return None
        c+=-q*x-(x*.01+.25)*sl-fee(x,q)
    return c
def settle_val(L,S):
    c=0
    for k,p,q in L:
        i=max(k-S,0) if p else max(S-k,0); c+=q*i-(.0015*i if q>0 else 0)
    return c
def em(ts,e):
    d=ts.normalize(); T=(pos[e]-pos[d]+.61*(930-ts.hour*60-ts.minute)/375)/250; return sc.asof(ts)*v.asof(ts)/100*T**.5
R=lambda x:round(x/50)*50; R1=lambda x:round(x/100)*100
def shapes(s,w):
    a=lambda x:R(s+x*w)
    C=[(a(1),0,-1),(a(2),0,1)]; P=[(a(-1),1,-1),(a(-2),1,1)]
    return dict(condor=C+P,put_spread=P,call_spread=C,strangle=[C[0],P[0]],iron_fly=[(a(0),0,-1),(a(0),1,-1),(a(1.5),0,1),(a(-1.5),1,1)],bull_call_buy=[(a(0),0,1),(a(1),0,-1)])
rows=[];miss=0
def add(n,ts,vals): 
    global miss
    if vals is None: miss+=1; return
    rows.append((n,ts.normalize(),reg.get(ts.normalize()),*[x*65 for x in vals]))
if mode=='sell':
    for a,e in zip(E,E[1:]):
        qe=Q(e); 
        if pos[e]-pos[a]>7: continue
        ts=days[pos[a]+1]+pd.Timedelta(minutes=600)
        if ts.normalize()<e:
            s,w=sc.asof(ts),em(ts,e)
            for n,L in shapes(s,w).items():
                o=[legs_open(qe,ts,L,x) for x in (1,2,0)]
                add('week '+n,ts,None if o[0] is None else [q+settle_val(L,settle[e]) for q in o])
                if n in('condor','strangle') and o[0] is not None:      # stop: close when loss reaches 1x credit
                    out=None
                    for t in pd.date_range(ts+pd.Timedelta(minutes=5),e+pd.Timedelta(minutes=900),freq='5min'):
                        if mn(t) not in qe.p: continue
                        x=[(qe.px(t,k,p,15),q) for k,p,q in L]
                        if any(z[0] is None for z in x): continue
                        if sum(z*q for z,q in x)+o[2]<-o[2]: out=t;break
                    if out is None: r=[q+settle_val(L,settle[e]) for q in o]
                    else: 
                        c=[legs_open(qe,out,[(k,p,-q) for k,p,q in L],z) for z in(1,2,0)]; r=None if c[0] is None else [i+j for i,j in zip(o,c)]
                    add('week '+n+' +stop',ts,r)
        ts=e+pd.Timedelta(minutes=570); s,w=sc.asof(ts),em(ts,e)
        for n,L in shapes(s,w).items():
            if n in('condor','strangle','iron_fly'):
                o=[legs_open(qe,ts,L,x) for x in(1,2,0)]; add('expiry-day '+n,ts,None if o[0] is None else [q+settle_val(L,settle[e]) for q in o])
        for i in range(pos[a]+1,pos[e]+1):
            d=days[i]; t0,t1=d+pd.Timedelta(minutes=570),d+pd.Timedelta(minutes=915); L=shapes(sc.asof(t0),em(t0,e))['condor']
            def rt(t0,t1,L):
                o=[legs_open(qe,t0,L,x) for x in(1,2,0)]; c=[legs_open(qe,t1,[(k,p,-q) for k,p,q in L],x) for x in(1,2,0)]
                return None if o[0] is None or c[0] is None else [i+j for i,j in zip(o,c)]
            if i<pos[e]:
                add('intraday condor',t0,rt(t0,t1,L)); L=shapes(sc.asof(t1),em(t1,e))['condor']; add('overnight condor',t1,rt(t1,days[i+1]+pd.Timedelta(minutes=570),L))
else:
    from trading_bot.scalp.lab import *; import trading_bot.scalp.lab as lab
    df,vx=load_instrument(Path(I),'NIFTY',1); B={k:build_bars(resample(df,k),'NIFTY',k,vx) for k in(3,5,15,25)}; cache={}; rng=np.random.default_rng(0)
    lo,hi=df.low.values,df.high.values; ix={mn(t):i for i,t in enumerate(df.index)}
    P=[('momentum_burst','trend_er','trail1.5',25),('momentum_burst','trend_er','time6_sl1.5',25),('momentum_burst','none','trail1.5',15),('momentum_burst','trend_er','trail1.5',15),('gap_fade','vix_11_20','trail1.5',3),('gap_fade','chop_er','time6_sl1.5',5),('orb','none','trail1.5',30)]
    B[30]=build_bars(resample(df,30),'NIFTY',30,vx)
    def price(b,t,name,mins):
        for j in range(len(t)):
            ts=b.ts[t.entry[j]]; d=ts.normalize(); q=bisect.bisect_left(E,d)
            if q>=len(E) or d<E[0] or pos[E[q]]-pos[d]>5: continue
            e=E[q]
            if e not in cache:
                if len(cache)>400: cache.clear()
                cache[e]=Q(e)
            x=b.ts[t.exit[j]]
            if t.reason[j] in('trail_stop','stop_loss','target'):
                i=ix.get(mn(x)); px=t.exit_px[j]
                if i is not None:
                    h=np.flatnonzero((lo[i:i+mins]<=px+.01)&(hi[i:i+mins]>=px-.01)); 
                    if len(h): x=df.index[i+h[0]]
            put=t.side[j]<0; L=[(R(t.entry_px[j]),put,1)]; r=[]
            for z in(1,2,0):
                o=legs_open(cache[e],ts,L,z); c=legs_open(cache[e],x,[(L[0][0],put,-1)],z); r.append(None if o is None or c is None else o+c)
            add(name,ts,None if r[0] is None else r)
    for f,fl,ex,k in P:
        b=B[k]; lg,sh=signals(b,Candidate(f,fl,ex,k)); price(b,simulate(b,lg,sh,EXITS[ex]),f'BUY {f}|{fl}|{ex}|{k}m',k)
        for _ in range(4):
            u=rng.random(len(b))<.5; a=lg|sh; price(b,simulate(b,a&u,a&~u,EXITS[ex]),f'  coin-flip of the above {f}|{fl}|{ex}|{k}m',k)
r=pd.DataFrame(rows,columns=['s','d','k','pnl','slip2','slip0']); r.to_csv(I+f'/../real_{mode}.csv',index=False)
g=r.groupby('s',sort=False); half=r.d.quantile(.5)
o=pd.DataFrame(dict(n=g.size(),avg=g.pnl.mean(),t=g.pnl.mean()/g.pnl.std()*g.size()**.5,win=g.pnl.apply(lambda x:(x>0).mean()*100),slip0=g.slip0.mean(),slip2=g.slip2.mean(),worst=g.pnl.min(),maxDD=g.pnl.apply(lambda x:(x.cumsum()-x.cumsum().cummax().clip(lower=0)).min()),h1=r[r.d<half].groupby('s').pnl.mean(),h2=r[r.d>=half].groupby('s').pnl.mean()))
o=o.join(r[r.k.isin(['bull','sideways','bear'])].pivot_table(index='s',columns='k',values='pnl')).join((r.pivot_table(index='s',columns=r.d.dt.year,values='pnl',aggfunc='sum')/1000).round(0))
print(r.d.min().date(),r.d.max().date(),'skipped (no price)',miss); print(o.round(1).loc[list(dict.fromkeys(r.s))].to_string())
