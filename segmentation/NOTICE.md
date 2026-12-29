# Origin and licence

This folder holds the code that produced the 20 segmentation videos of the study, and the Gradio web interface.

Six files are modified versions of files from [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), Copyright (c) OpenMMLab. They use the Apache License 2.0 (`LICENSE-APACHE-2.0.txt`):

- `MM-Segmentation/inference/video_demo.py`
- `MM-Segmentation/inference/video_demo_all_Networks.py`
- `MM-Segmentation/inference/video_inference_parallel.py`
- `MM-Segmentation/visualization/local_visualizer.py` (original: `mmseg/visualization/local_visualizer.py`, version 1.2.2)
- `InternImage/inference/video_demo.py`
- `InternImage/visualization/base.py` (original: `mmseg/models/segmentors/base.py`, version 0.30.0)

The changes run the inference for the networks of the study and set its colour scheme. All other files use the MIT licence of this repository. [InternImage](https://github.com/OpenGVLab/InternImage), MMSegmentation and the pretrained models are external projects and are not part of this folder.
