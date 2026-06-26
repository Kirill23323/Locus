#!/bin/bash
# Download SIFT datasets from ann-benchmarks.com

set -e

echo "Downloading SIFT datasets..."

wget -c http://ann-benchmarks.com/sift-128-euclidean.hdf5

echo "Done. Files:"
ls -lh *.hdf5