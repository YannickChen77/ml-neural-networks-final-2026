"""Central differences for the Post-LN Transformer in question 2 (NumPy only)."""
import json
from pathlib import Path
import numpy as np

rng=np.random.default_rng(42)
m,d,h,k,v,f,c=3,4,2,2,2,5,3
lam=.017
P={}
for a in range(h):
    for q,z in [('Q',k),('K',k),('V',v)]:
        P[f'W{q}{a}']=rng.normal(0,.3,(d,z));P[f'b{q}{a}']=rng.normal(0,.1,z)
for name,shape in [('Wo',(h*v,d)),('W1',(d,f)),('W2',(f,d)),('Wc',(d,c))]:P[name]=rng.normal(0,.3,shape)
for name,z in [('bo',d),('b1',f),('b2',d),('bc',c)]:P[name]=rng.normal(0,.15,z)
for a in [1,2]:P[f'g{a}']=rng.uniform(.8,1.2,d);P[f't{a}']=rng.normal(0,.1,d)
X=rng.normal(size=(m,d));labels=np.array([0,2,1]);target=np.eye(c)[labels]

def sm(s):
    e=np.exp(s-s.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)

def ln(u,g,t):
    z=u-u.mean(axis=1,keepdims=True);s=np.sqrt((z*z).mean(axis=1,keepdims=True)+1e-5);z=z/s
    return z*g+t,(z,s,g)

def lnb(g,cache):
    z,s,gamma=cache;q=g*gamma
    return (q-q.mean(axis=1,keepdims=True)-z*(q*z).mean(axis=1,keepdims=True))/s,(g*z).sum(axis=0),g.sum(axis=0)

def compute(X,P,back=False):
    heads=[];cache=[]
    for a in range(h):
        Q=X@P[f'WQ{a}']+P[f'bQ{a}'];K=X@P[f'WK{a}']+P[f'bK{a}'];V=X@P[f'WV{a}']+P[f'bV{a}']
        prob=sm(Q@K.T/np.sqrt(k));heads.append(prob@V);cache.append((Q,K,V,prob))
    C=np.concatenate(heads,axis=1);A=C@P['Wo']+P['bo']
    Z,l1=ln(X+A,P['g1'],P['t1']);T=Z@P['W1']+P['b1'];B=np.maximum(T,0)
    F=B@P['W2']+P['b2'];Y,l2=ln(Z+F,P['g2'],P['t2']);O=Y@P['Wc']+P['bc'];prob=sm(O)
    loss=-np.log(prob[np.arange(m),labels]).mean()+lam/2*sum(np.sum(q*q) for q in P.values())
    if not back:return loss
    G={};o=(prob-target)/m;G['Wc']=Y.T@o;G['bc']=o.sum(axis=0)
    r,G['g2'],G['t2']=lnb(o@P['Wc'].T,l2)
    G['W2']=B.T@r;G['b2']=r.sum(axis=0);t=(r@P['W2'].T)*(T>0)
    G['W1']=Z.T@t;G['b1']=t.sum(axis=0)
    u,G['g1'],G['t1']=lnb(r+t@P['W1'].T,l1)
    G['Wo']=C.T@u;G['bo']=u.sum(axis=0);cc=u@P['Wo'].T;gx=u.copy()
    for a,(Q,K,V,p) in enumerate(cache):
        gh=cc[:,a*v:(a+1)*v];gv=p.T@gh;gp=gh@V.T;gs=p*(gp-(gp*p).sum(axis=1,keepdims=True))
        gq=gs@K/np.sqrt(k);gk=gs.T@Q/np.sqrt(k)
        for q,gd in [('Q',gq),('K',gk),('V',gv)]:
            G[f'W{q}{a}']=X.T@gd;G[f'b{q}{a}']=gd.sum(axis=0);gx+=gd@P[f'W{q}{a}'].T
    for name in G:G[name]+=lam*P[name]
    return loss,G,gx,float(np.min(np.abs(T)))

def main():
    loss,G,gx,margin=compute(X,P,True);results={};step=1e-6
    for name,array in [*P.items(),('input',X)]:
        ana=gx if name=='input' else G[name];num=np.zeros_like(array)
        for idx in np.ndindex(array.shape):
            old=array[idx];array[idx]=old+step;plus=compute(X,P);array[idx]=old-step;minus=compute(X,P);array[idx]=old;num[idx]=(plus-minus)/(2*step)
        err=float(np.max(np.abs(ana-num)));rel=float(np.max(np.abs(ana-num)/np.maximum(1,np.abs(ana)+np.abs(num))))
        results[name]={'max_abs':err,'scaled_error':rel,'elements':array.size}
        assert err<1e-6,(name,err)
    result={'step':step,'loss':float(loss),'ReLU_min_abs_preactivation':margin,'checked_elements':sum(r['elements'] for r in results.values()),'max_abs_error':max(r['max_abs'] for r in results.values()),'details':results}
    path=Path(__file__).parent/'results'/'gradient_check.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
