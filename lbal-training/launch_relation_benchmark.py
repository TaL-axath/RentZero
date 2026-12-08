import os
if __name__=='__main__':
    os.environ['PYTHONHASHSEED']='0'
    os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    from benchmark_relations import main
    main()
