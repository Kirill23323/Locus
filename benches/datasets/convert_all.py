#!/usr/bin/env python3
"""
Convert all HDF5 datasets to fvecs/ivecs format.
Usage: python3 convert_all.py
"""
import os
import sys
import h5py
import struct
import numpy as np
from pathlib import Path


def write_fvecs(filename, vectors):
    """Write vectors to fvecs binary format."""
    with open(filename, 'wb') as f:
        for vec in vectors:
            f.write(struct.pack('i', len(vec)))
            f.write(np.asarray(vec, dtype=np.float32).tobytes())


def write_ivecs(filename, neighbors):
    """Write neighbor indices to ivecs binary format."""
    with open(filename, 'wb') as f:
        for row in neighbors:
            f.write(struct.pack('i', len(row)))
            f.write(np.asarray(row, dtype=np.int32).tobytes())


def convert_dataset(hdf5_path, output_dir):
    """Convert single HDF5 file to fvecs/ivecs."""
    print(f"\nProcessing {hdf5_path}...")
    
    try:
        with h5py.File(hdf5_path, 'r') as f:
            # Read datasets
            if 'train' in f:
                base = np.array(f['train'])
            elif 'base' in f:
                base = np.array(f['base'])
            else:
                print(f"  Warning: No base/train dataset found")
                return False
            
            if 'test' in f:
                query = np.array(f['test'])
            elif 'query' in f:
                query = np.array(f['query'])
            else:
                print(f"  Warning: No test/query dataset found")
                return False
            
            if 'neighbors' in f:
                neighbors = np.array(f['neighbors'])
            elif 'ground_truth' in f:
                neighbors = np.array(f['ground_truth'])
            else:
                print(f"  Warning: No neighbors/ground_truth found")
                neighbors = None
            
            # Determine metric
            metric = 'euclidean'
            for key in ('distance', 'metric'):
                if key in f.attrs:
                    val = f.attrs[key]
                    metric = val.decode('utf-8') if isinstance(val, bytes) else str(val)
                    break
        
        # Write files
        base_name = Path(hdf5_path).stem
        base_file = os.path.join(output_dir, f"{base_name}_base.fvecs")
        query_file = os.path.join(output_dir, f"{base_name}_query.fvecs")
        
        print(f"  Writing {base_file} ({base.shape})")
        write_fvecs(base_file, base)
        
        print(f"  Writing {query_file} ({query.shape})")
        write_fvecs(query_file, query)
        
        if neighbors is not None:
            gt_file = os.path.join(output_dir, f"{base_name}_groundtruth.ivecs")
            print(f"  Writing {gt_file} ({neighbors.shape})")
            write_ivecs(gt_file, neighbors)
        
        print(f"  Metric: {metric}")
        print(f"  Done!")
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    script_dir = Path(__file__).parent
    
    datasets = ['glove', 'sift', 'gist', 'mnist', 'fashion', 'nytimes', 'lastfm']
    
    for dataset in datasets:
        dataset_dir = script_dir / dataset
        if not dataset_dir.exists():
            continue
        
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print('='*60)
        
        # Find all HDF5 files
        hdf5_files = list(dataset_dir.glob('*.hdf5'))
        
        if not hdf5_files:
            print(f"  No HDF5 files found in {dataset_dir}")
            continue
        
        for hdf5_file in hdf5_files:
            convert_dataset(str(hdf5_file), str(dataset_dir))


if __name__ == '__main__':
    # Check dependencies
    try:
        import h5py
        import numpy
    except ImportError as e:
        print(f"Error: Missing dependency: {e}")
        print("Install with: pip3 install h5py numpy")
        sys.exit(1)
    
    main()