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
import pandas as pd
import openslide as ops
from transformers import AutoModel
from huggingface_hub import login

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Device: {device}')

def load_model():
    login("")
    titan = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
    model, transform = titan.return_conch()
    model.eval()
    model.to(device)
    titan.to(device)
    
    return titan, model, transform

def extract_features(tile, model, transform):
    image = Image.open(tile)
    image = transform(image).unsqueeze(0)
    with torch.inference_mode():
        feature_emb = model(image.to(device))
    
    return feature_emb

def s_encoder(model, features, coords, patch_size_level0):
    with torch.inference_mode():
        features = features.to(device)
        coords = coords.to(device)
        slide_embedding = model.encode_slide_from_patch_features(features, coords, patch_size_level0)

    return slide_embedding

def _get_coords(filename) -> Optional[np.ndarray]:
    if matches := re.match(r".*\((-?\d+),(-?\d+)\)\.jpg", str(filename)):
        coords = tuple(map(int, matches.groups()))
        assert len(coords) == 2, "Error extracting coordinates"
        return np.array(coords)
    else:
        return None

def _get_magnification(slide, csv_path):
    df = pd.read_csv(csv_path)
    df = df.astype(str)
    slide_path = df.loc[df['slide_id']==slide, 'slide_path']
    if slide_path.size != 1:
        print('Slide path not found in given CSV. Just computing CONCHv1.5 features')
        out = False
    else:
        try:
            slide_obj = ops.OpenSlide(slide_path.item())
            mag = slide_obj.properties[ops.PROPERTY_NAME_OBJECTIVE_POWER]
            ratio = int(mag) / 40
            out = int(1024 * ratio)
        except:
            print('Unable to read slide. Just computing CONCHv1.5 features')
            out = False
    return out

def main(input: Path, out_path: Path, out_path_slide: Path, ini, end, skip, overwrite, csv_path):
    out_path =Path(out_path)
    out_path.mkdir(exist_ok=True, parents=True)
    out_path_slide =Path(out_path_slide)
    out_path_slide.mkdir(exist_ok=True, parents=True)
    print('Loading model')
    titan, model, transform = load_model()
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
                    ps_l0 =_get_magnification(slide.name, csv_path)

                    # tiles embedding
                    with h5py.File(output, "w") as f:
                        f["coords"] = coords
                        f["feats"] = features.cpu().numpy()
                        f["coords"].attrs["patch_size_level0"] = ps_l0
                        f.attrs["extractor"] = "deepca_CONCHv1.5_extractor_v0.1"

                    # slide embedding
                    if ps_l0:
                        with h5py.File(str(output).replace(str(out_path), str(out_path_slide)), "w") as f:
                            f["coords"] = coords
                            f["feats"] = s_encoder(titan, features, torch.tensor(np.array(coords)), ps_l0).cpu().numpy()
                            f.attrs["patch_size_level0"] = ps_l0
                            f.attrs["extractor"] = "deepca_TITAN_extractor_v0.1"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create feature embeddings for pathology images with TITAN')
    parser.add_argument('input', help='Folder path where WSI tiles are stored')
    parser.add_argument('output_tile', help='Path to save tiles embedding to')
    parser.add_argument('output_slide', help='Path to save slides embedding to')
    parser.add_argument('id_paths', help='CSV file containing slide_id-slide_path correspondence')
    parser.add_argument('ini', help='Extract features from this ID onwards')
    parser.add_argument('end', help='Extract features until this ID')
    parser.add_argument('--skip', help='Skip these IDs. Comma-separated')
    parser.add_argument('--overwrite', default=0, help='Set to 1 to overwrite embeddings if already exit. Default: 0')
    args=parser.parse_args()
    skip=[int(x) for x in args.skip.split(',')] if args.skip is not None else []
    main(args.input, args.output_tile, args.output_slide, int(args.ini), int(args.end), skip, args.overwrite, args.id_paths)