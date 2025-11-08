# PLUMED Custom Libraries for Enhanced Sampling

This repository provides custom PLUMED modules that can be compiled as dynamic libraries and used during enhanced sampling runs. The provided `.cpp` files define specialized collective variables and bias functions for advanced molecular simulations.

---

## Project Structure


Each directory contains a C++ source file that can be compiled into a PLUMED-compatible dynamic library.

---

## Compilation Instructions

Ensure that **PLUMED v2.8** or **v2.9** is installed and accessible from your command line.

### 1. Compile the PIV Library

```bash
cd ./piv
plumed mklib PINESPIV.cpp
```
This will produce a shared library (e.g., **PINESPIV.so**) in the same directory.

### 2. Compile the ANN Bias Function Library

```bash
cd ./annbfunc
plumed mklib ANNB.cpp
```
This will create another shared library (e.g., **ANNB.so**).

---

## Using the Libraries in PLUMED

Once compiled, you can load the libraries in your plumed.dat input file as follows:
```bash
LOAD FILE=./piv/PINESPIV.so
LOAD FILE=./annbfunc/ANNB.so
```

After loading, the corresponding PLUMED actions defined in these libraries will be available in your simulation input.

Example usage in a plumed.dat file:

```bash
LOAD FILE=./piv/PINESPIV.so
LOAD FILE=./annbfunc/ANNB.so

piv: PINESPIV ...
# (your PIV parameters here)
...

bias: ANNB ...
# (your ANN biasing parameters here)
...
```
