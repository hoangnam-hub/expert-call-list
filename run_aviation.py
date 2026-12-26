"""Second case study: sustainable aviation technologies (van Santen, 2024), 10 stakeholders, 9 criteria."""
import numpy as np, csv
from scipy.optimize import linprog
from drsmaa import *
L=np.array([[float(x) for x in list(r.values())[2:]] for r in csv.DictReader(open('weights_vansanten2024_local.csv'))])
W=np.hstack([L[:,[0]]*L[:,3:6],L[:,[1]]*L[:,6:9],L[:,[2]]*L[:,9:12]]); W/=W.sum(1,keepdims=True); N=len(W)
S={}
for r in csv.DictReader(open('scores_vansanten2024.csv')): S.setdefault(int(r['year']),[]).append([float(x) for x in list(r.values())[2:]])
S={y:np.array(a) for y,a in S.items()}; NAMES=['N-octane','HEFA','LH2']; H,LH=1,2
def reversal_radius(c1,c2):
    seg=[]
    for a,b in zip(c1,c2):
        if b<=2*a: seg.append((b/2,2.0))
        else:
            seg.append((a,1.0))
            if np.isfinite(b): seg.append((b-a,1.0))
    need,cost=float(len(c1)),0.0
    for u,q in sorted(seg):
        t=min(q,need); cost+=t*u; need-=t
        if need<=1e-12: return cost/len(c1)
    return np.inf
def reversal_lp(c1,c2):
    n=len(c1); A=np.vstack([-np.r_[np.ones(n),2*np.ones(n)],np.hstack([np.eye(n),np.eye(n)])])
    fin=np.isfinite(c2)
    return linprog(np.r_[c1,np.where(fin,c2,0)]/n,A_ub=A,b_ub=np.r_[-n,np.ones(n)],bounds=[(0,1)]*n+[(0,1) if f else (0,0) for f in fin],method='highs').fun
if __name__=='__main__':
    g=np.array([.270,.056,.119,.100,.101,.126,.088,.071,.070])
    for y,A in S.items():
        V=W@A.T; w,_=winners(A,W); b=nominal_shares(A,W)
        print('\n==',y,'thesis group totals',np.round(A@g,2),'shares',dict(zip(NAMES,b)))
        print(' winners',[NAMES[k] for k in w],'margin HEFA-LH2',np.round(V[:,H]-V[:,LH],3),'pairwise HEFA>LH2',(V[:,H]>V[:,LH]).mean())
        dL=[dist_to_L(A,W,i) for i in range(3)]; dB=[dist_to_B(A,W,i) for i in range(3)]
        for i in range(3):
            print(f'  {NAMES[i]:9s}',' '.join('eps=%.2f [%.3f,%.3f]'%(e,1-V_C(dL[i],e),V_C(dB[i],e)) for e in (.01,.02,.05)),'chi2(.1) [%.2f,%.2f]'%phi_interval(b[i],.1),
              'eps*(.5)=%.4f'%breakdown_radius(dL[i],.5) if b[i]>=.5 else '', 'eps*(0+)=%.4f'%(dL[i].sum()/N))
        for k in (0,2): print('  reversal HEFA vs',NAMES[k],'%.5f  LP %.5f'%(reversal_radius(dL[H],dB[k]),reversal_lp(dL[H],dB[k])))
        print('  dL HEFA',np.round(dL[H],4),'\n  dB LH2',np.round(dB[LH],4))
    # effect of using the listed overall weights for stakeholder 9 instead of the products
    W2=W.copy(); W2[8]=W2[7]; print('\n2050 shares with the listed overall weights of stakeholder 9:',nominal_shares(S[2050],W2))
    # scores are integers on a 1-10 scale: perturb each by U(-0.5,0.5)
    rng=np.random.default_rng(1)
    for y,A in S.items():
        out=[]; rr=[]
        for t in range(400):
            Ap=np.clip(A+rng.uniform(-.5,.5,A.shape),1,10)
            b=nominal_shares(Ap,W); out.append(b)
            if b[H]>b[LH]: rr.append(reversal_radius(dist_to_L(Ap,W,H),dist_to_B(Ap,W,LH)))
        out=np.array(out); print(y,'HEFA strictly ahead of LH2 in %.1f%%, level %.1f%%, behind %.1f%%'%tuple(100*x for x in ((out[:,1]>out[:,2]).mean(),(out[:,1]==out[:,2]).mean(),(out[:,1]<out[:,2]).mean())),'HEFA share range',out[:,1].min(),out[:,1].max(),'reversal radius 5-95%%: %.4f-%.4f'%tuple(np.quantile(rr,[.05,.95])))
