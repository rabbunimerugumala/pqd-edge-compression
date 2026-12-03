import pandas as pd, numpy as np
from scipy import stats
d=pd.read_csv('eval_all.csv')
def vals(a,v,snr): return d[(d.arch==a)&(d.variant==v)&(d.snr==snr)].sort_values('seed').macro_f1.values*100
comps=[("cnn","qat_int8","ptq_int8"),("cnn","qat_int8","sp50"),("cnn","qat_int8","up75"),("cnn","qat_int8","fp32"),("cnn","sp50_qat","sp50"),
       ("ccanet","qat_int8","ptq_int8"),("ccanet","qat_int8","up75"),("ccanet","qat_int8","sp75"),("ccanet","qat_int8","fp32")]
rows=[]
for snr in ["clean","20dB"]:
    for a,x,y in comps:
        X,Y=vals(a,x,snr),vals(a,y,snr); D=X-Y; n=len(D)
        m=D.mean(); s=D.std(ddof=1); ci=stats.t.ppf(0.975,n-1)*s/np.sqrt(n)
        p=stats.ttest_rel(X,Y).pvalue; dz=m/s if s>0 else np.inf
        rows.append(dict(model=a,comparison=f"{x} − {y}",snr=snr,mean_diff=m,ci_lo=m-ci,ci_hi=m+ci,p=p,dz=dz))
r=pd.DataFrame(rows)
# Holm correction across all tests
order=np.argsort(r.p.values); m_=len(r); adj=np.empty(m_); run=0
for k,i in enumerate(order):
    run=max(run,min(1,(m_-k)*r.p.values[i])); adj[i]=run
r['p_holm']=adj
r.to_csv('stats.csv',index=False); pd.set_option('display.width',200); print(r.round(4))
# CI table for all variants
g=d.groupby(['arch','variant','snr']).macro_f1
ci=(g.agg(lambda s: stats.t.ppf(0.975,len(s)-1)*s.std(ddof=1)/np.sqrt(len(s)))*100)
ci.to_csv('ci95.csv')
