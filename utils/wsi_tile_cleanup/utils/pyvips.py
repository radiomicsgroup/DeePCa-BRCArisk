# import pyvips as vips
from PIL import Image
import numpy as np


# def read_image(image_path, discard_alpha=True, **kwargs):
#     vips_image = vips.Image.new_from_file(f"{image_path}", **kwargs)
    
#     if discard_alpha:
#         # n=3 discards alpha channel, keeping only r,g,b
#         vips_image = vips_image.extract_band(0, n=3)
    
#     return vips_image


# def split_rgb(vips_image):
#     bands = vips_image.bandsplit()
#     return bands

def read_image(image_path, dicard_alpha=True, **kwargs):
    pil_image = Image.open(image_path, **kwargs)

    if dicard_alpha:
        pil_image = pil_image.convert('RGB')
    
    return pil_image

def split_rgb(pil_image):
    return [np.array(b) for b in pil_image.split()]
