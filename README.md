# SIHNet

Deep Learning CT Analysis for Identifying Spontaneous Intracranial Hypotension with Subdural Hematoma

Abstract
Background
Subdural hematoma (SDH) secondary to spontaneous intracranial hypotension (SIH) is often challenging to differentiate from traumatic chronic subdural hematoma (CSDH), particularly if the orthostatic nature of the headache is not recognized. Cranial computed tomography (CT) is widely used as the initial imaging modality; however, SIH-induced SDHs and traumatic CSDHs frequently share similar CT characteristics. An automated method to identify SDH associated with SIH on CT scans could provide substantial clinical value.
Methods
We developed a lightweight 3D convolutional neural network, SIHNet, for automatic identification of SIH-induced SDH on CT images. We trained and internally validated SIHNet on 3D cranial CT scans from 212 SDH patients at Sir Run Run Shaw Hospital (Zhejiang University School of Medicine), including 146 SIH-induced SDH cases and 66 traumatic CSDH cases. The model’s generalizability was further evaluated on an independent external validation set of 18 confirmed SIH-induced SDH cases from the Second Affiliated Hospital of Zhejiang University School of Medicine.
Results
SIHNet achieved an identification accuracy of 88.71% on the internal validation set, outperforming all baseline deep learning models and even experienced neurosurgeons in a simulated diagnostic test. Gradient-weighted Class Activation Mapping (Grad-CAM) visualizations confirmed that SIHNet focused on image regions consistent with known SIH-induced SDH radiographic features. On the external validation set, SIHNet maintained a high accuracy of 83.33%, demonstrating robust performance.
Conclusion
SIHNet showed excellent performance in automatically identifying SIH-induced SDH on CT images. With its strong interpretability, SIHNet may serve as a clinical decision support tool.
Keywords: Spontaneous intracranial hypotension, Subdural hematoma, CT diagnosis, Deep learning, Convolutional neural network

Our model is developed based on the publicly available MedicalNet framework (https://github.com/Tencent/MedicalNet), with several task-specific modifications, including architectural redesign and task-oriented optimization, to better capture CT imaging features of SIH-induced SDH.

## Two feature examples

Each example contains a saved layer 4 feature tensor and the corresponding SIHNet predictions. The tensors have shape `(1, 512, 4, 64, 64)` and dtype `float32`. Neither example includes a raw CT scan.

| Example | Feature download | Reference outputs | Predicted class |
| --- | --- | --- | --- |
| 1 | [layer4_feature.rar](feature_case/layer4_feature.rar) | [feature_case](feature_case/) | 0 (traumatic CSDH) |
| 2 | [feature_case_2.zip](feature_case_2.zip) | Included in the ZIP | 1 (SIH-induced SDH) |

For example 1, extract the RAR into `feature_case/`. The older [layer4_output.rar](feature_case/layer4_output.rar) contains the same feature tensor. The files in `feature_case_reproduced/` are repeat predictions for example 1.

For example 2, extract the ZIP at the repository root. It creates `feature_case_2/` with `layer4_feature.npy`, `logits.npy`, `probabilities.npy`, and `prediction.txt`. The probability columns are ordered as traumatic CSDH (0) and SIH-induced SDH (1).

### Reproduce a prediction

The examples start at the classification head. To run [the inference script](infer_from_saved_feature.py), set `feature_path` to the extracted `layer4_feature.npy` for the selected example and choose a separate `output_dir` for each run. Set `weight_path` and `sets.pretrain_path` to your local model directory and pretraining checkpoint. The trained SIHNet checkpoint (`best_model_medicalnet_10.pth`) is available on request from the corresponding author.

```bash
python infer_from_saved_feature.py
```

Compare the reproduced logits, probabilities, and class with the reference files for the same example.
