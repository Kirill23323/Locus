#!/bin/bash
# Download MNIST datasets from ann-benchmarks.com

set -e

echo "Downloading MNIST datasets..."

wget -c http://ann-benchmarks.com/mnist-784-euclidean.hdf5

echo "Done. Files:"
ls -lh *.hdf5