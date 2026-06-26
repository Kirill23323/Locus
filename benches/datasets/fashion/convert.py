#!/usr/bin/env python3
"""
Convert Fashion-MNIST HDF5 to fvecs/ivecs.
Usage: python3 convert.py
"""
import sys
sys.path.insert(0, '..')
from convert_all import convert_dataset
from pathlib import Path

for hdf5 in Path('.').glob('*.hdf5'):
    convert_dataset(str(hdf5), '.')