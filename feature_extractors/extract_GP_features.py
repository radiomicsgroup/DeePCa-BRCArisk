# -*-coding:utf-8 -*-
import torch
import re, argparse, os
from PIL import Image
import timm
from huggingface_hub import login
from tqdm import tqdm
from pathlib import Path
from typing import Optional
from torchvision import transforms
import h5py
import numpy as np
from glob import glob

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Device: {device}')

def load_model():
    login("")

    model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    transform = transforms.Compose(
    [
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)
    model.eval()
    model.to(device)

    return model, transform

def extract_features(tile, model, transform):
    image = Image.open(tile)
    image = transform(image.convert("RGB")).unsqueeze(dim=0) # Image (torch.Tensor) with shape [1, 3, 224, 224] following image resizing and normalization (ImageNet parameters)
    model.eval()
    with torch.no_grad():
        feature_emb = model(image.to(device))
    
    return feature_emb

def s_encoder(tile_embed, coords):
    from prov_gigapath.gigapath import slide_encoder
    encoder = slide_encoder.create_model('/nfs/rnas/projects/DeePCa/code/prov_gigapath/slide_encoder.pth', "gigapath_slide_enc12l768d", 1536) #"hf_hub:prov-gigapath/prov-gigapath", "gigapath_slide_enc12l768d", 1536
    encoder.to(device).to(torch.float16)
    encoder.eval()
    with torch.no_grad():
        output = encoder(tile_embed.unsqueeze_(0).to(torch.float16), torch.tensor(coords).unsqueeze_(0))[0]
        
    return output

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
    model, transform = load_model()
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
                try: feats = [extract_features(tile, model, transform) for tile in tiles]
                except: continue
                if len(feats)!=0:
                    coords = [_get_coords(fn) for fn in tiles]
                    feats = torch.concat(feats)
                    
                    # tiles embeddings
                    with h5py.File(output, "w") as f:
                        f["coords"] = coords
                        f["feats"] = feats.cpu().numpy()
                        f.attrs["extractor"] = "deepca_gigapath_extractor_v0.1"
                    
                    # slide embedding
                    with h5py.File(str(output).replace(str(out_path), str(out_path_slide)), "w") as f:
                        f["coords"] = coords
                        f["feats"] = s_encoder(feats, np.array(coords)).cpu().numpy()
                        f.attrs["extractor"] = "deepca_gigapath_extractor_v0.1"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create feature embeddings for pathology images with UNI')
    parser.add_argument('input', help='Folder path where WSI tiles are stored')
    parser.add_argument('output_tile', help='Path to save tiles embedding to')
    parser.add_argument('output_slide', help='Path to save slide embedding to')
    parser.add_argument('ini', help='Extract features from this ID onwards')
    parser.add_argument('end', help='Extract features until this ID')
    parser.add_argument('--skip', help='Skip these IDs. Comma-separated')
    parser.add_argument('--overwrite', default=0, help='Set to 1 to overwrite embeddings if already exit. Default: 0')
    args=parser.parse_args()
    skip=[int(x) for x in args.skip.split(',')] if args.skip is not None else []
    main(args.input, args.output_tile, args.output_slide, int(args.ini), int(args.end), skip, args.overwrite)