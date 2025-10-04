# -*-coding:utf-8 -*-
import torch
import re, argparse, os
from PIL import Image
import timm
from huggingface_hub import login
from torchvision import transforms
from tqdm import tqdm
from pathlib import Path
from typing import Optional
import h5py
import numpy as np
from glob import glob

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Device: {device}')

def load_model(version):
    login("")
    model = timm.create_model(f"hf-hub:bioptimus/H-optimus-{version}", pretrained=True, init_values=1e-5, dynamic_img_size=False)
    transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.707223, 0.578729, 0.703617), 
                    std=(0.211883, 0.230117, 0.177517)),])
    model.eval()
    model.to(device)

    return model, transform

def extract_features(tile, model, transform):
    image = Image.open(tile)
    image = transform(image).unsqueeze(dim=0) # Image (torch.Tensor) with shape [1, 3, 224, 224] following image resizing and normalization (ImageNet parameters)
    with torch.inference_mode():
        feature_emb = model(image.to(device)) # Extracted features (torch.Tensor) with shape [1,1536]
    
    return feature_emb

def _get_coords(filename) -> Optional[np.ndarray]:
    if matches := re.match(r".*\((-?\d+),(-?\d+)\)\.jpg", str(filename)):
        coords = tuple(map(int, matches.groups()))
        assert len(coords) == 2, "Error extracting coordinates"
        return np.array(coords)
    else:
        return None

def main(input: Path, out_path: Path, ini, end, skip, overwrite, v):
    out_path =Path(out_path)
    out_path.mkdir(exist_ok=True, parents=True)
    print('Loading model')
    model, transform = load_model(v)
    for pt in range(ini,end+1):
        if pt not in skip:
            if len(str(pt))==1: pt='00'+str(pt)
            elif len(str(pt))==2: pt='0'+str(pt)
            slides = glob(os.path.join(input,f'deepca_{pt}/BLOCKS_norm/*'))
            for slide in tqdm(slides): ## TODO: slides could be more than one path
                try:
                    print(f'Processing: {slide}')
                    slide = Path(slide)
                    if (output := out_path / f"{slide.name}.h5").exists() and not overwrite:
                        print(f"{output} already exists.  Skipping...")
                        continue            
                    
                    tiles = list(slide.glob("*.jpg"))
                    feats = [extract_features(tile, model, transform) for tile in tiles]
                    if len(feats)!=0:
                        with h5py.File(output, "w") as f:
                            f["coords"] = [_get_coords(fn) for fn in tiles]
                            f["feats"] = torch.concat(feats).cpu().numpy()
                            f.attrs["extractor"] = f"deepca_H-Optimus-{v}_extractor_v0.1"
                except:
                    print(f"\nFailed slide {slide}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create feature embeddings for pathology images with UNI')
    parser.add_argument('input', help='Folder path where WSI tiles are stored')
    parser.add_argument('output', help='Path to save tiles embedding to')
    parser.add_argument('ini', help='Extract features from this ID onwards')
    parser.add_argument('end', help='Extract features until this ID')
    parser.add_argument('--version', default=0, choices=['0','1'], help='H-OPTIMUS version to use, 0 or 1')
    parser.add_argument('--skip', help='Skip these IDs. Comma-separated')
    parser.add_argument('--overwrite', default=0, help='Set to 1 to overwrite embeddings if already exit. Default: 0')
    args=parser.parse_args()
    skip=[int(x) for x in args.skip.split(',')] if args.skip is not None else []
    main(args.input, args.output, int(args.ini), int(args.end), skip, args.overwrite, args.version)