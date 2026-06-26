#!/bin/bash
# Download deep-image-96-angular dataset from ann-benchmarks.com

set -e

echo "Downloading deep-image-96-angular dataset..."

wget -c http://ann-benchmarks.com/deep-image-96-angular.hdf5

echo "Done. Files:"
ls -lh *.hdf5 