"""Developer-only static map builder; the installed runner never downloads maps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import struct
import urllib.request

import cv2
import numpy as np
from PIL import Image

MAPS={2001:'rageabyss',2002:'snakebog',2003:'dim-mine',2004:'moonclaw',2005:'labregan'}
BASE='https://yx-res.tdynast.com/azeroth_res/remote_res_haiwai/'


def decode_grid(data):
    version,_,width,height,tw,th,cols,rows,_,length=struct.unpack_from('<hi6HBi',data)
    if version!=8 or length%2 or min(width,height,tw,th,cols,rows)<=0:
        raise ValueError('Unsupported map header')
    records=data[23:23+length//2*3]
    if len(records)!=length//2*3:raise ValueError('Truncated map grid')
    states=[]
    for state,count in struct.iter_unpack('<HB',records):
        if count==0 or len(states)+count>cols*rows:raise ValueError('Invalid map run')
        states.extend([state]*count)
    if len(states)!=cols*rows:raise ValueError('Wrong map cell count')
    grid=((np.array(states,dtype=np.uint16).reshape(rows,cols)>>1)&127)<6
    return grid,(width,height),(tw,th)


def build(number,cache,output):
    name=MAPS[number];cache=cache/str(number);cache.mkdir(parents=True,exist_ok=True)
    def fetch(relative,filename):
        path=cache/filename
        if not path.exists():
            with urllib.request.urlopen(BASE+relative,timeout=30) as response:data=response.read()
            path.write_bytes(data)
        return path
    config=fetch(f'config/{number}.bin','map.bin')
    grid,size,tile=decode_grid(config.read_bytes())
    rows,cols=math.ceil(size[1]/tile[1]),math.ceil(size[0]/tile[0])
    cells=[(row,col) for row in range(rows) for col in range(cols)]
    def get(cell):
        row,col=cell;filename=f'r{row+1}_c{col+1}.jpg'
        return cell,fetch(f'map/{number}/{filename}',filename)
    print(f'{name}: {size}, grid {grid.shape}, {len(cells)} tiles',flush=True)
    art=Image.new('RGB',size)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (row,col),path in pool.map(get,cells):
            with Image.open(path) as image:
                if image.size!=tile:raise ValueError(f'Unexpected tile size: {path}')
                art.paste(image,(col*tile[0],row*tile[1]))
    output.mkdir(parents=True,exist_ok=True)
    small=art.resize((round(size[0]/2),round(size[1]/2)),Image.Resampling.LANCZOS)
    small.save(output/f'{name}-colour.webp',quality=95)
    gray=cv2.cvtColor(np.asarray(small),cv2.COLOR_RGB2GRAY)
    cv2.setNumThreads(2)
    keys,desc=cv2.SIFT_create(nfeatures=48000 if number==2003 else 24000,contrastThreshold=.012).detectAndCompute(gray,None)
    points=np.float32([k.pt for k in keys])*np.array(size)/small.size
    np.savez_compressed(output/f'{name}.npz',points=points.astype(np.float32),descriptors=desc.astype(np.uint8),
        walkable=grid,cell_size=np.array([60,60]),world_size=np.array(size),contrast_threshold=np.array(.012))
    manifest=dict(resource=number,world_size=size,grid_shape=grid.shape,walkable_cells=int(grid.sum()),
        tiles=len(cells),features=len(keys),source=BASE,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(cache.iterdir()) if p.is_file()})
    (cache/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'{name}: saved {len(keys)} features and {int(grid.sum())} walkable cells',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('maps',type=int,nargs='+',choices=MAPS)
    p.add_argument('--cache',type=Path,default=Path('inspection/navigation-build'))
    p.add_argument('--output',type=Path,default=Path('assets/navigation'))
    a=p.parse_args()
    for number in a.maps:build(number,a.cache,a.output)
