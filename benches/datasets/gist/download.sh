#!/bin/bash
# Download GIST datasets from ann-benchmarks.com

set -e

echo "Downloading GIST datasets..."

wget -c http://ann-benchmarks.com/gist-960-euclidean.hdf5

echo "Done. Files:"
ls -lh *.hdf5