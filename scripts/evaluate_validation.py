#!/usr/bin/env python3
"""Review downloaded epoch checkpoints locally, without accessing the test set."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',default='runs/kgddp6h-stage1-main')
    p.add_argument('--epochs',type=int,nargs='+',help='Optional one-based epoch numbers; default all epoch checkpoints')
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--data-root',help='Override checkpoint processed-data path if relocated')
    p.add_argument('--include-train',action='store_true',help='Also evaluate all training windows with identical balanced BCE in eval mode; takes longer')
    p.add_argument('--output',default='artifacts/kaggle_stage1_validation')
    args=p.parse_args()
    if args.batch_size<1 or args.threads<1 or (args.epochs and min(args.epochs)<1):p.error('Numeric settings must be positive')
    os.chdir(Path(__file__).resolve().parents[1])
    root=Path(args.run_dir)
    checkpoints=[root/f'epoch_{e:03d}.pt' for e in sorted(set(args.epochs))] if args.epochs else sorted(root.glob('epoch_*.pt'))
    if not checkpoints or any(not f.exists() for f in checkpoints):p.error('Copy the downloaded run folder locally; requested epoch files were not found')
    import torch
    from sepsis_rerun.validation_review import review
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(min(args.threads,2))
    review(checkpoints,args.output,args.device,args.batch_size,args.data_root,args.include_train)


if __name__=='__main__':main()
