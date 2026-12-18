# SIHNet

Deep Learning CT Analysis for Identifying Spontaneous Intracranial Hypotension in Patients with Bilateral Subdural Hematomas

## Abstract

Subdural hematoma (SDH) secondary to spontaneous intracranial hypotension (SIH) is often difficult to distinguish from traumatic chronic subdural hematoma (CSDH). This distinction is especially challenging when orthostatic headache is not recognized. Cranial computed tomography (CT) is widely used as the initial imaging modality. However, both conditions often share similar CT features. Automated identification of SIH-induced SDH on CT has potential clinical value.

We developed SIHNet, a 3D convolutional neural network (CNN), to distinguish these conditions in patients with CT-confirmed bilateral SDH. Training and internal validation used 227 cranial CT scans from 212 patients at Sir Run Run Shaw Hospital (Zhejiang University School of Medicine). The cohort included 146 patients with SIH-induced SDH and 66 with traumatic CSDH. An independent external cohort comprising 18 confirmed SIH-induced SDH cases from the Second Affiliated Hospital of Zhejiang University School of Medicine was used to estimate sensitivity.

SIHNet achieved an accuracy of 88.71% (95% CI: 79.03%–96.72%) on the internal validation set. The corresponding ROC-AUC was 0.9511 (95% CI: 0.8884–0.9931). Across ten training runs, SIHNet had higher mean accuracy and ROC-AUC than the 13 baseline models evaluated in this study. In the external cohort containing only SIH-induced SDH cases, SIHNet achieved a sensitivity of 83.33% (15/18).

SIHNet shows promising internal classification performance in patients with CT-confirmed bilateral SDH. These findings suggest the feasibility of using CT-based deep learning to distinguish SIH-induced SDH from traumatic CSDH in this population.

**Keywords:** Spontaneous intracranial hypotension, Subdural hematoma, CT diagnosis, Deep learning, Convolutional neural network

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
