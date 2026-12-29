import flights as A,csv,time
from multiprocessing import Pool
H={}
for r in csv.DictReader(open(A.ST+'n_connectivity_interaction/raw_results.csv')): H.setdefault(int(r['N']),set()).add(float(r['HEARING_RANGE_M']))
J=[(dict(N=20,N_VICTIMS=6,HEARING_RANGE_M=h),s) for h in sorted(H[20],reverse=True) for s in range(1,21)]
if __name__=='__main__':
    t=time.time()
    with Pool(2) as p:
        for i,_ in enumerate(p.imap_unordered(A.go,J)):
            if i%5==0: print(i,round(time.time()-t),flush=True)
    print('DONE',round(time.time()-t),flush=True)
