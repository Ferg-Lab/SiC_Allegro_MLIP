# Delta Learning Setup

This guide explains how to set up the environment and install the necessary dependencies to train **Delta Learning** using **Allegro** and **NequIP**. This installation would create execeutable **nequip-train** which can read the **LJ_parameters.pth** file and train the network. 

---

##  1. Create the Conda Environment

Use the provided `environment.yml` file to create a new Conda environment:

```bash
conda env create -f environment.yml
```

##  2. Activate the Environment

After the environment is created, activate it:

```bash
conda activate delta_learning
```

##  3. Install NequIP

Navigate to the **nequip-0.6.0** subfolder and install it:

```bash
cd nequip-0.6.0
pip install -e .
```

This nequip module was obtained from the Materials Intelligence Group @ Harvard University Github page (https://github.com/mir-group/nequip). Nequip module has been modified to add the LJ prior part. 

##  4. Install Allegro

Next, navigate to the **allegro-0.2.0** subfolder and install it:

```bash
cd ../allegro-0.2.0
pip install -e .
```

This allegro module was obtained from the Materials Intelligence Group @ Harvard University Github page (https://github.com/mir-group/allegro). This particular version is not currently available. Therefore, we have added it here.


