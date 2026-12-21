"""Robustness analyses added in the revision (Section 4.9, Table 9).

Usage:
    python robustness_analysis.py run2_samples.csv

Input: item-level outputs (columns model, variant, quant, bench, lang, key, correct).
Outputs:
    rq1_robustness.csv  - RQ1 excess under raw drop, relative drop R and normalized loss L,
                          item-level and (Belebele) passage-level bootstrap, Holm-adjusted p.
    rq2_robustness.csv  - RQ2 imatrix-gain difference, item- and passage-level.
100,000 bootstrap resamples (10 chunks of 10,000). Belebele keys are "link|question_number";
the passage is the link.
"""
import sys, numpy as np, pandas as pd
S=pd.read_csv(sys.argv[1]); OUT="rq1_robustness.csv"; NCH=10; CH=10000; C=25.0
S['passage']=np.where(S.bench=='Belebele', S.key.str.split('|').str[0], S.key)
def holm(p):
    p=np.asarray(p,float);n=len(p);o=np.argsort(p);adj=np.empty(n);run=0
    for r,i in enumerate(o): run=max(run,(n-r)*p[i]); adj[i]=min(1,run)
    return adj
pval=lambda x: min(1.0,2*min((x<=0).mean(),(x>=0).mean()))
def stats(fa,fe,qa,qe):
    da=fa-qa; de=fe-qe
    return dict(raw=da-de, norm=100*da/(fa-C)-100*de/(fe-C), rel=100*da/fa-100*de/fe)
rows=[]
for (m,b),g in S.groupby(['model','bench']):
    piv=g.pivot_table(index=['key','passage'],columns=['variant','quant','lang'],values='correct')
    pas=piv.index.get_level_values('passage'); up,pidx=np.unique(pas,return_inverse=True); n=len(pas)
    v={k:piv[k].values.astype(np.float32) for k in piv.columns}
    cells=sorted({(c[0],c[1]) for c in piv.columns if c[1]!='F16'})
    acc={(c,lvl,k):[] for c in cells for lvl in ['item','passage'] for k in ['raw','norm','rel']}
    rng=np.random.default_rng(20261206)
    for _ in range(NCH):
        I=rng.integers(0,n,(CH,n))
        P=rng.integers(0,len(up),(CH,len(up))); W=np.stack([np.bincount(r,minlength=len(up)) for r in P]).astype(np.float32)[:,pidx]; Ws=W.sum(1)
        means={'item':lambda x:x[I].mean(1)*100,'passage':lambda x:(W@x)/Ws*100}
        for lvl in ['item','passage']:
            if lvl=='passage' and b!='Belebele': continue
            mf=means[lvl]; F={L:mf(v[('static','F16',L)]) for L in ['ar','en']}
            for c in cells:
                st=stats(F['ar'],F['en'],mf(v[(c[0],c[1],'ar')]),mf(v[(c[0],c[1],'en')]))
                for k in st: acc[(c,lvl,k)].append(st[k])
    fa,fe=v[('static','F16','ar')].mean()*100, v[('static','F16','en')].mean()*100
    for c in cells:
        qa,qe=v[(c[0],c[1],'ar')].mean()*100, v[(c[0],c[1],'en')].mean()*100
        pt=stats(fa,fe,qa,qe)
        r=dict(model=m,variant=c[0],quant=c[1],bench=b,acc_f16_ar=fa,acc_f16_en=fe,drop_ar=fa-qa,drop_en=fe-qe,
               L_ar=100*(fa-qa)/(fa-C),L_en=100*(fe-qe)/(fe-C),R_ar=100*(fa-qa)/fa,R_en=100*(fe-qe)/fe,
               E_raw=pt['raw'],E_norm=pt['norm'],E_rel=pt['rel'])
        for lvl in ['item','passage']:
            for k in ['raw','norm','rel']:
                L=acc[(c,lvl,k)]
                if not L: continue
                x=np.concatenate(L); r[f'{k}_{lvl}_lo'],r[f'{k}_{lvl}_hi']=np.percentile(x,[2.5,97.5]); r[f'p_{k}_{lvl}']=pval(x)
        rows.append(r)
D=pd.DataFrame(rows); D['collapsed']=(D.L_ar>100)&(D.L_en>100)
for k in ['raw','norm','rel']:
    D[f'p_{k}_item_holm']=holm(D[f'p_{k}_item'])
    pp=np.where(D.bench=='Belebele',D[f'p_{k}_passage'],D[f'p_{k}_item']); D[f'p_{k}_pas']=pp; D[f'p_{k}_pas_holm']=holm(pp)
D.to_csv(OUT,index=False); print('done',len(D))

# ---------------- RQ2 ----------------
import sys, numpy as np, pandas as pd
S=pd.read_csv(sys.argv[1]); B=10000; C=25.0; NCH=10
S['passage']=np.where(S.bench=='Belebele', S.key.str.split('|').str[0], S.key)
def holm(p):
    p=np.asarray(p,float);n=len(p);o=np.argsort(p);adj=np.empty(n);run=0
    for r,i in enumerate(o): run=max(run,(n-r)*p[i]); adj[i]=min(1,run)
    return adj
pval=lambda x: min(1.0,2*min((x<=0).mean(),(x>=0).mean()))
rows=[]
for (m,b),g in S.groupby(['model','bench']):
    piv=g.pivot_table(index=['key','passage'],columns=['variant','quant','lang'],values='correct')
    pas=piv.index.get_level_values('passage'); up,pidx=np.unique(pas,return_inverse=True)
    rng=np.random.default_rng(777); n=len(pas)
    IS=[rng.integers(0,n,(B,n)) for _ in range(NCH)]
    WS=[np.stack([np.bincount(r,minlength=len(up)) for r in rng.integers(0,len(up),(B,len(up)))]).astype(np.float32)[:,pidx] for _ in range(NCH)]
    for q in ['Q6_K','Q4_K_M','Q3_K_M','Q2_K']:
        v={k:piv[k].values for k in piv.columns}
        def G(mean):
            out=[]
            for L in ['ar','en']:
                f=mean(v[('static','F16',L)]); s=mean(v[('static',q,L)]); im=mean(v[('imatrix',q,L)])
                out.append(100*(im-s)/(f-C))
            return out[0]-out[1], out
        pt,(ga,ge)=G(lambda x:x.mean()*100)
        r=dict(model=m,quant=q,bench=b,G_ar=ga,G_en=ge,Gdiff=pt)
        x=np.concatenate([G(lambda x:x[I].mean(1)*100)[0] for I in IS]); r.update(item_lo=np.percentile(x,2.5),item_hi=np.percentile(x,97.5),p_item=pval(x))
        if b=='Belebele':
            x=np.concatenate([G(lambda x:(W@x.astype(np.float32))/W.sum(1)*100)[0] for W in WS]); r.update(pas_lo=np.percentile(x,2.5),pas_hi=np.percentile(x,97.5),p_pas=pval(x))
        else: r.update(p_pas=r['p_item'])
        rows.append(r)
D=pd.DataFrame(rows); D['p_item_holm']=holm(D.p_item); D['p_pas_holm']=holm(D.p_pas)
D.to_csv('rq2_robustness.csv',index=False)
