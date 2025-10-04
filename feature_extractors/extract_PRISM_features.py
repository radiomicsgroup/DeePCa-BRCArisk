# -*-coding:utf-8 -*-
import torch
import re, argparse, os
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from typing import Optional
import h5py
import numpy as np
from glob import glob
import timm
from timm.layers import SwiGLUPacked
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from transformers import AutoModel
from huggingface_hub import login

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Device: {device}')

def load_model():
    login("")
    prism = AutoModel.from_pretrained('paige-ai/Prism', trust_remote_code=True)
    prism.to(device)
    model = timm.create_model("hf-hub:paige-ai/Virchow", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    model.eval()
    model.to(device)
    
    return prism, model, transforms

def extract_features(tile, model, transform):
    image = Image.open(tile)
    image = transform(image).unsqueeze(0)
    with torch.inference_mode():
        output = model(image.to(device))
    feature_emb = torch.cat([output[:, 0], output[:, 1:].mean(1)], dim=-1)  # size: 1 x 2560
    
    return feature_emb

def s_encoder(model, features):
    with torch.inference_mode():
        features = features.unsqueeze(0).to(device)
        repr = model.slide_representations(features)

    return repr

def _get_coords(filename) -> Optional[np.ndarray]:
    if matches := re.match(r".*\((-?\d+),(-?\d+)\)\.jpg", str(filename)):
        coords = tuple(map(int, matches.groups()))
        assert len(coords) == 2, "Error extracting coordinates"
        return np.array(coords)
    else:
        return None

def main(input: Path, out_path: Path, out_path_slide: Path, ini, end, skip, overwrite):
    out_path =Path(out_path)
    out_path.mkdir(exist_ok=True, parents=True)
    out_path_slide =Path(out_path_slide)
    out_path_slide.mkdir(exist_ok=True, parents=True)
    print('Loading model')
    prism, model, transform = load_model()
    for pt in range(ini,end+1):
        if pt not in skip:
            if len(str(pt))==1: pt='00'+str(pt)
            elif len(str(pt))==2: pt='0'+str(pt)
            slides = glob(os.path.join(input,f'deepca_{pt}/BLOCKS_norm/*'))
            for slide in tqdm(slides): ## TODO: slides could be more than one path
                print(f'Processing: {slide}')
                slide = Path(slide)
                if (output := out_path / f"{slide.name}.h5").exists() and not overwrite:
                    print(f"{output} already exists.  Skipping...")
                    continue

                tiles = list(slide.glob("*.jpg"))
                feats = [extract_features(tile, model, transform) for tile in tiles]
                
                if len(feats)!=0:
                    coords = [_get_coords(fn) for fn in tiles]
                    features = torch.concat(feats)
                    reprs = s_encoder(prism, features)

                    # tiles embedding
                    with h5py.File(output, "w") as f:
                        f["coords"] = coords
                        f["feats"] = features.cpu().numpy()
                        f.attrs["extractor"] = "deepca_VIRCHOW_extractor_v0.1"

                    # slide embedding
                    with h5py.File(str(output).replace(str(out_path), str(out_path_slide)), "w") as f:
                        f["coords"] = coords
                        f["feats"] = reprs['image_embedding'].cpu().numpy()
                        f["latents"] = reprs['image_latents'].cpu().numpy()
                        f.attrs["extractor"] = "deepca_PRISM_extractor_v0.1"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create feature embeddings for pathology images with TITAN')
    parser.add_argument('input', help='Folder path where WSI tiles are stored')
    parser.add_argument('output_tile', help='Path to save tiles embedding to')
    parser.add_argument('output_slide', help='Path to save slides embedding to')
    parser.add_argument('ini', help='Extract features from this ID onwards')
    parser.add_argument('end', help='Extract features until this ID')
    parser.add_argument('--skip', help='Skip these IDs. Comma-separated')
    parser.add_argument('--overwrite', default=0, help='Set to 1 to overwrite embeddings if already exit. Default: 0')
    args=parser.parse_args()
    skip=[int(x) for x in args.skip.split(',')] if args.skip is not None else []
    main(args.input, args.output_tile, args.output_slide, int(args.ini), int(args.end), skip, args.overwrite)