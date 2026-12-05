# Autonomous Driving Simulator

This project includes camera-based steering prediction, a simulator controller, and recorded driving telemetry.

- [Training and analysis notebook](PartB/CIA1_PartB_Final.ipynb)
- [Simulator controller and models](PartB/autonomous/)
- [Driving dataset](PartB/dataset/)
- [Experiment outputs](PartB/outputs/)
- [Learning-rule experiments](PartA/)

## Camera dataset

The 2,191 original camera images are grouped into three ZIP files. From the repository root, run these commands to restore the image paths used by the dataset:

```shell
python -m zipfile -e PartB/dataset/center-images.zip PartB/dataset
python -m zipfile -e PartB/dataset/left-images.zip PartB/dataset
python -m zipfile -e PartB/dataset/right-images.zip PartB/dataset
```

See [the original project notes](README.txt) for source attribution and verification limits.
