# PLUMED Custom Libraries for Enhanced Sampling

This repository provides custom PLUMED modules that can be compiled as dynamic libraries and used during enhanced sampling runs. The provided `.cpp` files define specialized collective variables and bias functions for advanced molecular simulations.

---

## 📁 Project Structure


Each directory contains a C++ source file that can be compiled into a PLUMED-compatible dynamic library.

---

## ⚙️ Compilation Instructions

Ensure that **PLUMED v2.8** or **v2.9** is installed and accessible from your command line.

### 1. Compile the PIV Library

```bash
cd ./piv
plumed mklib PINESPIV.cpp

cd ./annbfunc
plumed mklib ANNB.cpp

