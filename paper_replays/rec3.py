import rec2;from multiprocessing import Pool
J=[({},s) for s in range(21,41)]+[({'ATTACK_PROFILE':'none'},s) for s in range(21,41)]+[({'ATTACK_PROFILE':'ramp'},s) for s in range(21,41)]+[({'ATTACK_MAGNITUDE_M':.5,'ATTACK_STEP_SIZE_M':.5,'ATTACK_SOPHISTICATION':'smart'},s) for s in range(1,21)]
if __name__=='__main__':
    with Pool(2) as p: p.map(rec2.go,J,chunksize=1)
    print('DONE3')
