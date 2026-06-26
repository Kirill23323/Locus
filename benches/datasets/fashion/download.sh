#!/bin/bash
# Download Fashion-MNIST datasets from ann-benchmarks.com

set -e

echo "Downloading Fashion-MNIST datasets..."

wget -c http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

echo "Done. Files:"
ls -lh *.hdf5