#!/bin/bash
# Download GloVe datasets from ann-benchmarks.com

set -e

echo "Downloading GloVe datasets..."

wget -c http://ann-benchmarks.com/glove-25-angular.hdf5
wget -c http://ann-benchmarks.com/glove-50-angular.hdf5
wget -c http://ann-benchmarks.com/glove-100-angular.hdf5
wget -c http://ann-benchmarks.com/glove-200-angular.hdf5

echo "Done. Files:"
ls -lh *.hdf5