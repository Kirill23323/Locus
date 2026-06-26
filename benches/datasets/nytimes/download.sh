#!/bin/bash
# Download NYTimes datasets from ann-benchmarks.com

set -e

echo "Downloading NYTimes datasets..."

wget -c http://ann-benchmarks.com/nytimes-256-angular.hdf5

echo "Done. Files:"
ls -lh *.hdf5