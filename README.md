# 3D variational inversion of frequency-domain airborne EM data

The code uses a pretrained forward operator and a spatially correlated normalizing flow to estimate 3D resistivity and its uncertainty.

| Case | Stations | Grid (north × east × depth) |
| --- | ---: | --- |
| `staggered` | 462 | 74 × 74 × 20 |
| `ovid` | 462 | 74 × 74 × 20 |
| `orkdalen` | 3,949 | 472 × 302 × 20 |

Each station has ten response channels at five frequencies. See [config](config/) for the case settings.

## Setup

Use Python 3.10. Full inversion requires a CUDA GPU.

```bash
python -m pip install -r requirements.txt
python verify_package.py
```

## Inputs and execution

**The forward operator and pretrained weights are not included.** To request them, please contact the corresponding author of the paper.

Observation tables and resistivity models are held separately. Contact the maintainers about access. [NGU](https://www.ngu.no/om-ngu/kontakt-ngu) manages access to the field data.

Arrange `data/` and `weights/` as listed in [inputs_to_copy.json](inputs_to_copy.json). The example below copies the OVID inputs, checks them and starts the inversion.

```bash
python copy_inputs.py --source-root /path/to/inputs --case ovid --include-large
python run_case.py --case ovid
python run_case.py --case ovid --execute
```

Use `staggered` or `orkdalen` for the other cases. Omit `--execute` to check inputs only. Results go to a new folder under `runs/`.
