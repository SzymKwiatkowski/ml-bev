# ZPO Project

# Environment
Create conda environment via:
```bash
conda create --name ml python=3.8 -y
```

```bash
source activate ml
```

Then install dependencies:
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 lightning -c conda-forge -c pytorch -c nvidia # Only for cuda 12.1 support for different check pytorch
```
as well as lightning
```bash
conda install lightning -c conda-forge
```

Afterwards install remaining dependencies
```bash
pip install tensorboardX nuscenes-devkit efficientnet_pytorch scikit-learn scikit-image matplotlib
```

## Config
Using template files provided and changing data to corresponding data you can use repository.

`train.py` takes one argument of name config which is yaml file which template is placed in templates directory.

## Using config file
Copy config file to main directory:
```bash
cp templates/config.yaml.template config.yaml
```

Then insert your required credentials

## Pylint
For linux bash pylint is supported via command:
```bash
bash pylint.sh
```

Either way add pylint to IDE or editor to work with project without failing on push.