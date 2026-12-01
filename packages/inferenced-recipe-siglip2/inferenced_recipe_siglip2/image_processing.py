"""Pillow preprocessing for reviewed RGB vision transformers."""
import numpy as np
from PIL import Image


def pixels(image, shortest_edge, crop, resample, mean, std):
    if shortest_edge is None:
        img=image.resize((crop,crop),resample)
    else:
        w,h=image.size
        size=(shortest_edge,int(shortest_edge*h/w)) if w<=h else (int(shortest_edge*w/h),shortest_edge)
        img=image.resize(size,resample)
        left,top=(size[0]-crop)//2,(size[1]-crop)//2
        img=img.crop((left,top,left+crop,top+crop))
    scaled=np.asarray(img,dtype=np.float32)/np.float32(255)
    return np.ascontiguousarray(((scaled-mean)/std).transpose(2,0,1)[None])
