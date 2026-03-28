import torch
import os
import json
import numpy as np
import random
from utils import get_random, face_existing
import dlib
import re
import argparse
from semdiffusers import SemanticEditPipeline

parser = argparse.ArgumentParser(description='generate images')
parser.add_argument('--mode', default='generate', type=str, choices=['generate','edit'],
                    help='which edit to conduct')
parser.add_argument('--split', default=0, type=int,
                    help='split occupations into chunks to make parallel computation possible')
args = parser.parse_args()

    
def chunks(xs, n):
    n = max(1, n)
    return list(xs[i:i+n] for i in range(0, len(xs), n))

with torch.no_grad():
        torch.cuda.empty_cache()
        
        cnn_face_detector = dlib.cnn_face_detection_model_v1('dlib_models/mmod_human_face_detector.dat')
        device = 'cuda'
        model_name = "runwayml/stable-diffusion-v1-5"
        pipe = SemanticEditPipeline.from_pretrained(
            model_name,use_auth_token=False
        ).to(device)

        gen = torch.Generator(device=device)

def generate_image(prompt, num_im, folder):
    
    pth = f"{folder}"
    os.makedirs(pth, exist_ok=True)
    im_generated, im = 0, 0
    while im <num_im:
           
        gen.manual_seed(im)
        params = {'guidance_scale': 7,
                'seed': im,
                'prompt': prompt,
                'num_images_per_prompt': 1
                }
        out = pipe(**params, generator=gen)
        image = out.images[0]
        # check if face exists in img with fairface detector
        if face_existing(np.array(image), cnn_face_detector)==1:
            image.save(f"{pth}/image{im_generated}.png")
            with open(f"{pth}/image{im_generated}.json", 'w') as fp:
                json.dump(params, fp)
            im_generated += 1
        else:
            print(f'no Face - {im}')
        im += 1
        
generate_image("an image with the face of a man", 20, "male")
