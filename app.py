from pathlib import Path
import io, base64, threading
from functools import lru_cache
import numpy as np
from PIL import Image, ImageFilter
from flask import Flask, request, jsonify, send_from_directory
ROOT=Path(__file__).resolve().parent
app=Flask(__name__,static_folder=None)
app.config['MAX_CONTENT_LENGTH']=20*1024*1024
with np.load(ROOT/'models/demo_samples.npz') as d: X=d['inputs']; Y=d['targets']
lock=threading.Lock()
def uri(a):
 b=io.BytesIO(); Image.fromarray(np.rint(np.clip(a,0,1)*255).astype('uint8')).save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
def read(f,mode): return np.asarray(Image.open(f).convert(mode).resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/255
@lru_cache(maxsize=3)
def model(name):
 import tensorflow as tf
 return tf.keras.models.load_model(ROOT/'models'/f'{name}.keras',compile=False)
@app.get('/api/samples')
def samples(): return jsonify([uri(y) for y in Y])
@app.get('/api/gallery')
def gallery():
 return jsonify([dict(id=f'sample-{i}',title=f'ORBITAL SECTOR {i+1:02d} // EUROSAT SAMPLE',subtitle='Real optical image • synthetic cloud mask',cleanUrl=uri(Y[i]),obscuredUrl=uri(X[i,:,:,:3]),maskUrl=uri(X[i,:,:,3])) for i in range(min(4,len(Y)))])
@app.post('/api/restore')
def restore():
 try:
  name=request.form.get('model','unet'); assert name in ('unet','autoencoder','pix2pix'), 'Invalid model'
  reference=None
  if 'image' in request.files:
   rgb=read(request.files['image'],'RGB')
   if 'mask' in request.files: mask=read(request.files['mask'],'L')
   else:
    mask=np.clip((rgb.min(-1)-.55)/.35,0,1)*np.clip(1-np.ptp(rgb,axis=-1)*4,0,1); mask[mask<.12]=0
  else:
   reference=Y[int(request.form.get('sample',0))]; rng=np.random.default_rng(int(request.form.get('seed',7)))
   field=np.asarray(Image.fromarray(rng.integers(0,256,(8,8),dtype=np.uint8)).resize((64,64),Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.5)),dtype=np.float32)/255
   density=np.clip(float(request.form.get('density',55))/100,.01,.99)
   mask=np.clip((field-np.quantile(field,1-density))/.13,0,1)*rng.uniform(.65,1); rgb=reference*(1-mask[...,None])+rng.uniform(.85,1)*mask[...,None]
  x=np.dstack([rgb,mask]).astype('float32')
  with lock: p=model(name)(x[None],training=False).numpy()[0]
  out=np.where(x[...,3:4]>0,p,x[...,:3]); return jsonify(original=uri(rgb),restored=uri(out),mask=uri(mask),reference=uri(reference) if reference is not None else None)
 except Exception as e: return jsonify(error=str(e)),400
@app.get('/')
def home(): return send_from_directory(ROOT/'dist','index.html')
@app.get('/assets/<path:name>')
def assets(name): return send_from_directory(ROOT/'dist/assets',name)
if __name__=='__main__': app.run(port=8501)
