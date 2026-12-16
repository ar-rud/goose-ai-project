# 🪿Semantic segmentation of unstructured scenes, based on GOOSE dataset


## Team

| Name | GitHub | Role |
|---|---|---|
| Artur Rudish | [@ar-rud](https://github.com/ar-rud) | training, metrics evaluation, prediction |
| Denys Marchenko | [@SpyderEater](https://github.com/SpyderEater) | Data pipeline, modeling, lightweight Linknet exploring |


## Data

Data loading:
use this [repo](https://github.com/FraunhoferIOSB/goose_dataset/tree/main)   to see instructions on hoe to prepare dataset


<img width="2339" height="693" alt="image" src="https://github.com/user-attachments/assets/0f51e4f8-41b8-4c26-b380-882e9e393b2b" />



### [GOOSE dataset](https://goose-dataset.de/) structure:

```
├── images
|   ├── test
|       ├── scenario01
|       ├── scenario02
|       ├── ...
|       └── scenario_N
|   ├── train
|   └── val
├── labels
|   ├── train
|   └── val
└──
```

images direcory contains camera photos of different scenarios.

labels directory has 3 types of masks:
- _color       -- 64-class colored segmentation mask 
- _labelids    -- 64-class grayscale mask
- _instanceids -- grayscale mask that saves only specific objects(not used for our current purposes)

### Classes structure

<img width="902" height="863" alt="image" src="https://github.com/user-attachments/assets/0942c345-c658-4dae-9a45-dd83db59f17b" />


## Baseline approach

<img width="1228" height="701" alt="image" src="https://github.com/user-attachments/assets/4a05071d-32d5-43e5-8d16-fe989de5c0fb" />


As a baseline model for semantic segmentation we used Unet, standart for such purposes due to its "skip connections" mechanism that allows decoder to get detailed data from encoder.


baseline 20 epoch unet

<img width="188" height="356" alt="image" src="https://github.com/user-attachments/assets/eb7beb7d-5ca4-4232-8bf7-390e363029bd" />



pipeline (weighted cross-entropy as loss function + data augmentation) 13 epoch

<img width="188" height="356" alt="image" src="https://github.com/user-attachments/assets/9d2c2b46-e8f9-429f-81b8-492de2b53ab0" />


## 3 new models, trained on 1920 -> 1280 reduced dataset. 

Trained and tested on Goose-Ex dataset.
IoU on validation

<img width="1935" height="1185" alt="image" src="https://github.com/user-attachments/assets/8f7a0ca4-3038-47d5-8dce-ca38266e4046" />

inference visualization

<img width="1991" height="829" alt="inference_visualisation" src="https://github.com/user-attachments/assets/ed056334-a315-4659-bc29-077370e5add6" />


## Segformer-b2 vs baseline
Both models were evaluated on the same **962 unseen test images** at full resolution using the exact same protocol: mean per-image IoU across the **11 valid GOOSE supercategories** (`void` excluded; U-Net scored `0.3027` when `void` is included)
<img width="1094" height="693" alt="segf-b2" src="https://github.com/user-attachments/assets/2f27e1fc-9eae-4726-831c-ccf94a1d1f2b" />


### example of inference
Test image | ground truth | SegFormerB2 prediction

<img width="1595" height="393" alt="segf-b2_visual" src="https://github.com/user-attachments/assets/60dafc4e-de3c-4e69-9b7a-d088451f7e65" />


## Important
Change paths to proper ones before running scripts.

## AI usage

Claude - data preprocessing
Gemini - data preprocessing, also metrics evaluation discussed


## Contribution statement

| Member | Contribution |
|---|---|
| Artur Rudish | 40% |
| Denys Marchenko | 60% |

Both members agree with the above distribution.


