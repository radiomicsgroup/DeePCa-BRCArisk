# DeePCa-BRCArisk
Util code for the development and validation of a BRCArisk predictive model from prostate cancer H&E slides.

[Journal Link]() | [Cite](#reference)

## Images preprocessing
1. WSI tesellation: refer to `extractTile-ws.py` from the [KatherLab/preProcessing](https://github.com/KatherLab/preProcessing) repository.
2. Artifacts cleaning: run `utils/clean_tiles.py`
3. Tiles normalization: refer to `Normalize.py` from the [KatherLab/preProcessing](https://github.com/KatherLab/preProcessing) repository.

## Features extraction
We provide scripts to extract features embeddings using different foundation models in `feature_extractors/`. For environment requirements and pre-trained model weights, refer to the specific repository or hugging face page:

| Foundation model  | GitHub repository | Hugging Face page |
| ----------------- | ----------------- | ----------------- |
| cTransPath  | github.com/Xiyue-Wang/TransPath  |
| UNI  | github.com/mahmoodlab/UNI | huggingface.co/MahmoodLab/UNI |
| UNIv2 | github.com/mahmoodlab/UNI | huggingface.co/MahmoodLab/UNI2-h |
| CONCH | github.com/mahmoodlab/CONCH | huggingface.co/MahmoodLab/CONCH |
| CONCHv1.5 | github.com/mahmoodlab/CONCH | huggingface.co/MahmoodLab/conchv1_5 |
| Prov-GigaPath | github.com/prov-gigapath/prov-gigapath | huggingface.co/prov-gigapath/prov-gigapath |
| VIRCHOW | | huggingface.co/paige-ai/Virchow2 |
| VIRCHOWv2 | | huggingface.co/paige-ai/Virchow |
| H-OPTIMUS-0 | | huggingface.co/bioptimus/H-optimus-0 |
| PRISM | | huggingface.co/paige-ai/Prism |
| TITAN | github.com/mahmoodlab/TITAN | huggingface.co/MahmoodLab/TITAN |

## Model training and evaluation
To create cross-validation splits maintaining even cohorts distribution use `run_create_splits.sh` (dependency: [CLAM/create_splits_seq.py](http://github.com/mahmoodlab/CLAM))

#### Multiple instance learning
To train/evaluate using CLAM or MIL, refer to the [CLAM](http://github.com/mahmoodlab/CLAM) repository and set _model_type_ option _clam_sb_ or _mil_, respectively.

#### Linear probing
We provide `linear_probe.py` to train and evaluate a linear model given slide-level feature embeddings. (Partly developed with code from the [TITAN](https://github.com/mahmoodlab/TITAN) repository).

For training:
```bash
python linear_probe.py path/to/slides_info.csv \
       path/to/features/directory/ \
       output/path/ \
       --split_dir path/to/train_val_test/splits/ \
       --weighted_loss
```
For evaluation:
```bash
python linear_probe.py path/to/slides_info.csv \
       path/to/features/directory/ \
       output/path/ \
       --stage deploy
```

#### Finetuning
Refer to the [Prov-GigaPath](https://github.com/prov-gigapath/prov-gigapath) repository to finetune the Prov-GigaPath slide-level foundation model.
We adapt their finetuning receipt as follows to finetune PRISM and TITAN foundation models.

Create an encoder selector function in the ClassificationHead class.
```python
def select_encoder(self, encoder_name, input_dim, **kwargs):
        if encoder_name=='gigapath':
            model = slide_encoder.create_model('slide_encoder.pth', 'gigapath_slide_enc12l768d',
                                                in_chans=input_dim, **kwargs)
        elif encoder_name in ['titan', 'prism']:
            from huggingface_hub import login
            from transformers import AutoModel 
            login("")
            model = AutoModel.from_pretrained('MahmoodLab/TITAN' if encoder_name=='titan' else 'paige-ai/Prism',
                                               trust_remote_code=True)
            model = model.train()
        else:
            raise NotImplementedError(f'Model {encoder_name} not implemented. Please, try "gigapath", "titan" or "prism"')
        
        return model
```
Initializate the selected model:
```python
def init(self, [...]):

[...]

self.slide_encoder = self.select_encoder(encoder_name, input_dim, **kwargs)

[...]
```

Selectively forward from GigaPath slide encoder, TITAN vision encoder or PRISM image resampler:
```python
def forward(self, [...]):

    [...]
    
    if self.encoder_name=='gigapath':
        img_enc = self.slide_encoder.forward(images, coords, all_layer_embed=True)
        img_enc = [img_enc[i] for i in [self.feat_layer]]
        img_enc = torch.cat(img_enc, dim=-1)
    elif self.encoder_name=='titan':
        img_enc = self.slide_encoder.vision_encoder.forward(images, coords, pch_size_l0[0])
    elif self.encoder_name=='prism':
        output = self.slide_encoder.image_resampler.forward(images)
        img_enc = output['image_embedding']
    
    [...]
  
    return logits
```

## Explainability
1. Attention maps extraction: refer to `CLAM/create_heatmaps.py` in [CLAM](http://github.com/mahmoodlab/CLAM) repository
2. Connected components: run `utils/connected_components.py`
3. Nuclear features extraction:
   - Create a QuPath project and load your WSIs
   - Color deconvolve a representative image and modify vectors values in `utils/run_and_export_cell_detection_measurements.groovy`
   - Run `utils/run_and_export_cell_detection_measurements.groovy` (cell segmentation parameters may need finetuning for particular sets of WSIs)
4. Associate cells to corresponding tiles and attention score: `utils/extract_features_attention.py` (dependency: [CLAM/utils](http://github.com/mahmoodlab/CLAM))

## Requirements

**Hardware**
- For feature extraction: NVIDIA GPU with ≥ 16 GB VRAM.

**Software**
- Linux, Python 3.10, CUDA 12.x
- [OpenSlide](https://openslide.org/) system library (`sudo apt install openslide-tools`)

**Installation**
```bash
conda create -n brcarisk python=3.10 -y
conda activate brcarisk
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

**Model weights**
- Prov-GigaPath: request access on [Hugging Face](https://huggingface.co/prov-gigapath/prov-gigapath), then log in with `huggingface-cli login`.
- DeePCa-BRCArisk classifier weights will be made available as a versioned release of this repository (archived on Zenodo) upon publication.

## Reference
If you find our work useful in your research or if you use parts of this code please consider citing:

C. Macarro, P. Cresta-Morgado, E. Castro, et al. Deep learning-based pathology biomarker predicts BRCA1/2 status and prognosis in prostate cancer. _Under Review_ 

## License
This repository is distributed under the **Attribution-NonCommercial-ShareAlike 4.0 International license** ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0)). Copyright (c) 2025, Fundació Privada Institut d’Investigació Oncològica de Vall d’Hebron (Vall d'Hebron Institute of Oncology (VHIO), Barcelona, Spain). All rights reserved. See licence here: [LICENSE.txt](LICENSE.txt) 
