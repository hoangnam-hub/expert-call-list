"""Effect of the three-decimal rounding of the published local weights on the second case study."""
import numpy as np
from run_aviation import L,S,H,LH,reversal_radius
from drsmaa import *
rng=np.random.default_rng(2)
for y,A in S.items():
    r=[];b9=0;lead=[]
    for t in range(300):
        P=np.clip(L+rng.uniform(-.0005,.0005,L.shape),0,1)
        W=np.hstack([P[:,[0]]*P[:,3:6],P[:,[1]]*P[:,6:9],P[:,[2]]*P[:,9:12]]);W/=W.sum(1,keepdims=True)
        b=nominal_shares(A,W);lead.append(tuple(b.round(2)))
        r.append(reversal_radius(dist_to_L(A,W,H),dist_to_B(A,W,LH)) if b[H]>b[LH] else 0.)
    print(y,set(lead),'radius %.5f-%.5f'%(min(r),max(r)))
