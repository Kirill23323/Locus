# LOCUS — Build and Test Guide

## Requirements

Install dependencies:

```bash
sudo apt update
sudo apt install -y build-essential cmake git libomp-dev
```

Python environment (in the root folder):

```bash
python3 -m venv venv 
source ./venv/bin/activate
pip install numpy
pip install h5py
```


## Build Instructions

The project supports multiple SIMD backends via CMake options.


Commands in the root folder!!!

### AVX2 (x86_64, recommended)

```bash
cmake -B build/avx2 -DLOCUS_ENABLE_AVX2=ON
cmake --build build/avx2 -j

```

---

### SSE4.2

```bash

cmake -B build/avx2 -DLOCUS_ENABLE_SSE=ON
cmake --build build/avx2 -j

```

---

### Scalar (no SIMD)

```bash
cmake -B build/scalar
cmake --build build/scalar -j
```

---

### NEON (ARM)

On ARM (aarch64), NEON is enabled automatically:

```bash

cmake -B build/neon
cmake --build build/neon -j
```

---

### Build with AddressSanitizer (debugging)

```bash

cmake -B build/asan \
      -DCMAKE_BUILD_TYPE=Debug \
      -DLOCUS_USE_ASAN=ON

cmake --build build/asan -j

```

---


## Running tests from Project Root

Example:

```bash
./build/avx2/tests/Locus_tests
```

With filter:

```bash
./build/avx2/tests/Locus_tests --gtest_filter=VectorStorage.*
```

## Running benches from Project Root

Don't forget to download the datasets beforehand and convert them to fvecs and ivecs formats!!!

See the instructions in the `datasets` folder.

Example:

```bash
./build/avx2/benches/benchmark_sift
```

---


## Notes

* All vectors in `VectorStorage` are normalized during insertion.
* Not all benchmarks have been implemented yet.
* A more comprehensive set of instructions, including a full description of how the parameters work, may be added soon.
* The project is still in its early stages of development and may contain bugs in the code, which will be fixed over time :D
* Current build from June 27, 2026




