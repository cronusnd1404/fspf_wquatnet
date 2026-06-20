# Pose-Invariant Face Recognition via Feature-Space Pose Frontalization

This repository contains the code implementation for the ICIP 2025 accepted paper [Pose-Invariant Face Recognition via Feature-Space Pose Frontalization](https://arxiv.org/abs/2505.16412) by Nikolay Stanishev, Yuhang Lu, and Touradj Ebrahimi.

# Results

## Paper results

| Method                   | CPLFW | CFP-FP | LFW   | CALFW | AgeDB-30 |
|--------------------------|-------|--------|-------|-------|----------|
| pre-training (stage one) | 93.58 | 98.60  | 99.82 | 96.03 | 98.13    |
| fine-tuning (stage two)  | 93.83 | 98.67  | 99.83 | 96.05 | 98.13    |

## Reproduced results

After the code clean-up and re-organization, we have re-run the experiments and obtained the following results (the difference is due to the file system indexing order during the data loading process which is now omitted):

| Method                                                                                                         | CPLFW | CFP-FP | LFW   | CALFW | AgeDB-30 |
|----------------------------------------------------------------------------------------------------------------|-------|--------|-------|-------|----------|
| [pre-training (stage one)](https://drive.google.com/file/d/1gOui-e9vyH9ijPx-Ua5R3IO92t8wP2XE/view?usp=sharing) | 93.65 | 98.76  | 99.78 | 96.05 | 98.2     |
| [fine-tuning (stage two)](https://drive.google.com/file/d/10QcM-HHBlmArC6S-SJmBa6M9V5QqVCcV/view?usp=sharing)  | 93.85 | 98.87  | 99.78 | 96.06 | 98.13    |

# Getting Started

## Prerequisites

To run the code, you need a conda environment with the required dependencies. You can create the environment using the provided `environment.yml` file. If you want to use `pip` instead, `requirements.txt` file is also available.

```bash
conda env create --name fspf --file=environment.yml
conda activate fspf
```

## Dataset Preparation

### Required Data and Models

For reproducing our work and results, you will need the following datasets and models:

#### Training datasets:

- **MS1M-RetinaFace** provided by [InsightFace](https://github.com/deepinsight/insightface/tree/master). It is a clean version of the MS1M dataset which comprises 5.1M face images belonging to 93k identities. It can be downloaded from [here](https://github.com/deepinsight/insightface/tree/master/recognition/_datasets_).
- **MS1M-Pose-Sim** provided by [Attention-guided Progressive Mapping for Profile Face Recognition](https://github.com/hjy1312/AGPM) paper. This synthetic dataset with pose-variant face images for pair-wise fine-tuning contains 532,244 images with pose angles ranging from 0&deg; to 90&deg;. Downloading instructions can be found in the [AGPM repository](https://github.com/hjy1312/AGPM/blob/main/README.md) but only `/train_dataset/simulated_img_with_pose.txt` and `/train_dataset/real_simulated_for_googlenet.tar.gz` files from their training data are required.

#### Evaluation datasets:

- **CPLFW**
- **CFP-FP**
- **LFW**
- **CALFW**
- **AgeDB**

There processed files are provided by InsightFace. **CFP-FP**, **LFW**, **AgeDB** can be found in the **MS1M-RetinaFace** dataset archive. **CPLFW** and **CALFW** can be obtained from **CASIA-Webface** archive.

#### Models:

- **HopeNet: 300W-LP, alpha 2** model used for pose estimation. It can be downloaded from [HopeNet repository](https://github.com/natanielruiz/deep-head-pose/blob/master/README.md).

### Data Preprocessing

#### 1) Download and extract the required datasets and models as described above.

All of the downloaded datasets and models should be placed in the `${DATA_DIR}/` directory. For extracting the datasets, this commands can be used:

- **MS1M-RetinaFace** and **CASIA-Webface**:

```bash
unzip ms1m-retinaface-t1.zip
unzip faces_webface_112x112.zip
```

- **MS1M-Pose-Sim**:

```bash
tar -zxvf real_simulated_for_googlenet.tar.gz
```

At the end of this step, the `${DATA_DIR}/` directory should contain the following structure:

```
${DATA_DIR}
├── ms1m-retinaface-t1
│   ├── train.idx
│   ├── train.rec
│   └── train.lst
├── train_dataset
│   ├── simulated_img_with_pose.txt
│   └── real_simulated_for_googlenet
├── test
│   ├── cplfw.bin
│   ├── cfp_fp.bin
│   ├── lfw.bin
│   ├── calfw.bin
│   └── agedb_30.bin
└── models
    └── pose
        └── hopenet_alpha2.pkl
```

In addition, the `${DATA_DIR}` environment variable should be changed in the shell scripts (`data_pre_processing.sh`, `train_pre_train.sh`, `train_fine_tune.sh`, `test_lfw_pre_train.sh`, `test_lfw_fine_tune.sh`) to reflect the directory path where the datasets and models are stored.

#### 2) Prepare the datasets for training.

Preprocessing of the datasets takes place before the training process. It includes the following steps:

- **MS1M-Pose-Sim** dataset preprocessing:
  - Removal of the images path prefix in the `simulated_img_with_pose.txt` file.
  - Inclusion of the images with head angles [-35&deg;, -25&deg;, -15&deg;, -5&deg;, 5&deg;, 15&deg;, 25&deg;, 35&deg;] in the `simulated_img_with_pose.txt` file.
  - Change the image labels (people's identifiers) to correspond with the **MS1M-RetinaFace** dataset.
  - Perform face detection, alignment, and cropping on the images.
  - Save the processed images and update the `simulated_img_with_pose.txt` file in the `${DATA_DIR}/processed_train_dataset`.
- **MS1M-RetinaFace** and **MS1M-Pose-Sim** pose invariant dataset creation (versions of the datasets containing only images with yaw, pitch, or roll angles more than 40&deg;):
  - Filtering the `train.idx` (**MS1M-RetinaFace**) and `simulated_img_with_pose.txt` (**MS1M-Pose-Sim**) files based on the angles computed by the HopeNet model.
  - Saving the filtered images in the `train_pose_invariant.idx` (**MS1M-RetinaFace**) and `simulated_img_with_pose_pose_invariant.txt` (**MS1M-Pose-Sim**) files.

##### 2.1) Preprocess the datasets (optional - you can skip this step and use the provided preprocessed datasets).

The following command will execute the specified preprocessing steps for the datasets:

```bash
sh data_pre_processing.sh
```

##### 2.2) Use the provided preprocessed datasets (optional - if you skip step 2.1).

You can download the [preprocessed datasets](https://drive.google.com/drive/folders/1ZhHxXdFJrh8SNS-8lPhfcLPcC3Acqbng?usp=sharing) and extract them into the `${DATA_DIR}/` directory:

```bash
unzip processed_train_dataset.zip
unzip ms1mv3_pose_invariant.zip
```

At the end of this step, the `${DATA_DIR}/` directory should have those additional directories and files:

```
${DATA_DIR}
...
├── ms1m-retinaface-t1
│   ...
│   └── train_pose_invariant.idx
└── processed_train_dataset
    ├── simulated_img_with_pose.txt
    ├── simulated_img_with_pose_pose_invariant.txt
    └── real_simulated_for_googlenet
```

## Training

Reproducing the results of our work requires two-stage training strategy:

- pre-training the entire face recognition pipeline on all the data from the **MS1M-RetinaFace** and **MS1M-Pose-Sim** datasets.

![Pre-training figure](./figures/pretrain-stage.png)

- fine-tuning the feature space pose frontalization module (FSPFM) on the pose-invariant datasets created in the previous step.

![Fine-tuning figure](./figures/finetune-stage.png)

There are two scripts for the two training stages. They are going to train the models by the data and model configurations specified in the `config/data_config.yaml` and `config/model_config.yaml` files. To start the training process, run the following commands:

```bash
sh train_pre_train.sh
sh train_fine_tune.sh
```

## Evaluation

To evaluate the trained models, we provide two scripts for testing the pre-trained and fine-tuned models on the LFW dataset. The evaluation can be performed using the following commands:

```bash
sh test_lfw_pre_train.sh
sh test_lfw_fine_tune.sh
```

# Training Tricks

To fasten the training process, some caching of model features, and embeddings is applied for the pre-trained elements of the face recognition pipeline.

- **Pose Embeddings** - during training, and testing, the pose embeddings are coming from the filesystem. They are stored there during the first loading of the corresponding dataset from the outputs of the **HopeNet: 300W-LP, alpha 2** model. They can be located in the `${DATA_DIR}/pose/` directory, where for each dataset split, pose information file can be found for the whole dataset, and an embedding directory under `${DATA_DIR}/pose/embeddings` contains the embeddings for each individual image. For this purpose, `core.data.pose_estimation.PoseEstimationMixin` class is used.

- **Frontal Features** - during fine-tuning, the pre-trained model responsible for the extraction of the features from the most frontal face image for the given identity is not loaded in the memory. Instead, the features are cached in the filesystem during the first load of the corresponding dataset. The features are stored in the `${DATA_DIR}/frontal_features/` directory, where for each dataset split, an information file can be found as well as the cached features inside  `${DATA_DIR}/frontal_features/features` directory. For this purpose, `core.data.feature_extractor.FrontalFeatureExtractorMixin` class is used.

## Use the provided cached data (optional - in case you want to speed up the process).

You can download the [cached frontal features](https://drive.google.com/file/d/1ssGKvZ3pVQiVqB6Gkcq3XcI8XklvLddg/view?usp=sharing) and extract them into the `${DATA_DIR}/` directory:

```bash
unzip frontal_features.zip
```

At the end of this step, the `${DATA_DIR}/` directory should have those additional directories and files:

```
${DATA_DIR}
...
└── frontal_features
    ├── ms1mv3.txt
    └── features
        └── ms1mv3
```

You should fix the paths inside the txt files of the frontal features directories to reflect the actual location of the data files.

If you want to use the provided cached pose embeddings, you can contact us for sharing the data.

# Citation

If this code or the paper have be useful for your research, please cite our paper:

```bibtex
@INPROCEEDINGS{11084749,
  author={Stanishev, Nikolay and Lu, Yuhang and Ebrahimi, Touradj},
  booktitle={2025 IEEE International Conference on Image Processing (ICIP)}, 
  title={Pose-Invariant Face Recognition via Feature-Space Pose Frontalization}, 
  year={2025},
  pages={588-593},
  doi={10.1109/ICIP55913.2025.11084749}
}
```
