import torch
import clip
from PIL import Image
import logging
import pandas as pd
import glob 
import os
from io import BytesIO
from PIL import UnidentifiedImageError
import subprocess

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-L/14", device=device)

if torch.cuda.is_available():
    torch.device('cuda')
else:
    torch.device('cpu')
    
class dwebpException(Exception):
    pass

def dwebp(file: str):
    webp = subprocess.run(
        f"dwebp  {file} -quiet -o -", shell=True, capture_output=True
    )
    if webp.returncode != 0:
        raise dwebpException(webp.stderr.decode())
    else:
        return Image.open(BytesIO(webp.stdout))

def load_dir(path):
    tmp = []
    
    for file in glob.glob(path):
        with torch.no_grad():
            try:
                img = Image.open(file)
            except UnidentifiedImageError:
                if os.path.splitext(file)[1].lower() == ".webp":
                    img = dwebp(file)
                  
                else:
                    raise
            prep = preprocess(img).unsqueeze(0).to(device)
            emb = model.encode_image(prep)
            tmp.append(emb.cpu())
    return tmp

