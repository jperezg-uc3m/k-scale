#!/usr/bin/env python3
"""Run the existing kscale package on the YARN driver only; no attacks.

Spark is used for cluster lifecycle and Hadoop filesystem access, not distributed
computation. Native package dependencies must be shipped in a packed environment.
Completed local stages are copied to HDFS before the next stage starts.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--source-format', choices=['yjmob','standard'], default='yjmob')
    p.add_argument('--sample-users', type=positive, default=500)
    p.add_argument('--time-window-seconds', type=float, default=3600.)
    p.add_argument('--K', type=positive, default=499)
    p.add_argument('--k-values', nargs='+', type=positive, default=[2,5,10])
    p.add_argument('--workers', type=positive, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--reciprocal-candidates', action='store_true')
    p.add_argument('--accuracy-metrics', action='store_true')
    args = p.parse_args()
    import math
    if not math.isfinite(args.time_window_seconds) or args.time_window_seconds < 0 or args.seed < 0:
        p.error('Time window and seed must be nonnegative and finite.')
    if not 2 <= min(args.k_values) <= max(args.k_values) <= args.sample_users:
        p.error('Require 2 <= k <= sample-users.')
    if not max(args.k_values)-1 <= args.K < args.sample_users:
        p.error('Require max(k)-1 <= K < sample-users.')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ.setdefault(key,'1')
    from pyspark.sql import SparkSession
    import kscale
    from kscale import read_and_parse_data,build_KNN,compute_C_tilde,nu_k_pick,generalize_Sigma,calculate_metrics
    from kscale._io import read_metadata
    spark = SparkSession.builder.appName('kscale-single-node-pipeline').getOrCreate()
    sc = spark.sparkContext
    PathJ = sc._jvm.org.apache.hadoop.fs.Path
    conf = sc._jsc.hadoopConfiguration()
    out = args.out.rstrip('/')
    dest = PathJ(out)
    fs = dest.getFileSystem(conf)
    source = PathJ(args.input)
    source_fs = source.getFileSystem(conf)
    started = False

    def marker(name, value):
        stream = fs.create(PathJ(out+'/'+name),False)
        try:
            stream.write(bytearray((value+'\n').encode('utf-8')))
        finally:
            stream.close()

    try:
        if sc.master=='yarn' and (fs.getUri().getScheme()!='hdfs' or source_fs.getUri().getScheme()!='hdfs'):
            raise ValueError('YARN execution requires HDFS input and output.')
        if not source_fs.exists(source):
            raise FileNotFoundError(args.input)
        if fs.exists(dest):
            raise FileExistsError(out+' already exists; choose a new --out.')
        fs.mkdirs(dest)
        started = True
        marker('_RUN_INFO.json',json.dumps(dict(vars(args), application_id=sc.applicationId,
            execution='single Python driver; no executor computation',kscale_path=kscale.__file__),indent=2))
        print(f'Application: {sc.applicationId}\nPackage: {kscale.__file__}\nOutput: {out}',flush=True)
        with tempfile.TemporaryDirectory(prefix='kscale-driver-') as temporary:
            local = Path(temporary)
            # Explicit .parquet suffix also supports partitioned Parquet directories.
            is_dir = source_fs.getFileStatus(source).isDirectory()
            local_input = local / ('input.parquet' if is_dir or args.input.rstrip('/').endswith('.parquet') else 'input.csv')
            print('Downloading input to driver local disk...',flush=True)
            source_fs.copyToLocalFile(False,source,PathJ(str(local_input)),True)
            def stage(name, destination, action):
                print('START '+name,flush=True)
                start = time.monotonic()
                action()
                # Copy directory only after its local stage completed successfully.
                remote = PathJ(out+'/'+name)
                fs.mkdirs(remote.getParent())
                fs.copyFromLocalFile(False,False,PathJ(str(destination)),remote)
                marker(name+'/_STAGE_SUCCESS','complete')
                print(f'DONE {name}: {time.monotonic()-start:.1f}s; saved to HDFS',flush=True)
                return destination
            S = local/'Sigma'
            stage('Sigma',S,lambda:read_and_parse_data(local_input,S,source_format=args.source_format,
                sample_users=args.sample_users,time_window_seconds=args.time_window_seconds,random_state=args.seed))
            U = read_metadata(S)['U']
            if args.K >= U or max(args.k_values) > U:
                raise ValueError(f'Require K<U and k<=U; U={U}.')
            N = local/'KNN'
            stage('KNN',N,lambda:build_KNN(S,N,K=args.K,backend='exact',workers=args.workers))
            C = local/'C_tilde'
            stage('C_tilde',C,lambda:compute_C_tilde(S,N,C,workers=args.workers,
                reciprocal_candidates=args.reciprocal_candidates))
            for k in sorted(set(args.k_values)):
                A,G = local/f'k_{k}'/'A',local/f'k_{k}'/'Sigma_tilde'
                stage(f'k_{k}/A',A,lambda:nu_k_pick(C,A,k=k))
                stage(f'k_{k}/Sigma_tilde',G,lambda:generalize_Sigma(S,A,G,workers=args.workers))
                if args.accuracy_metrics:
                    M = local/f'k_{k}'/'metrics'
                    stage(f'k_{k}/metrics',M,lambda:calculate_metrics(S,G,M,verify_containment=True))
        marker('_PIPELINE_SUCCESS','complete')
        print('Pipeline completed; all results saved. No attacks executed.',flush=True)
    except Exception as error:
        if started:
            try:
                marker('_FAILED.txt',type(error).__name__+': '+str(error))
            except Exception:
                pass
        raise
    finally:
        spark.stop()


if __name__=='__main__':
    main()
