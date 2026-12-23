"""FastAPI API and Three.js application, both served by one Hugging Face Space."""
from contextlib import asynccontextmanager
from pathlib import Path
from io import BytesIO
import json
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from model import ROOT, compare, warmup, MODELS

MAX_BYTES=10*1024*1024
Image.MAX_IMAGE_PIXELS=30_000_000
@asynccontextmanager
async def lifespan(app):
    await run_in_threadpool(warmup)
    yield
app=FastAPI(title='VisionCompare AI',version='1.0.0',lifespan=lifespan,docs_url=None,redoc_url=None)
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['GET','POST'],allow_headers=['*'])

@app.get('/docs', include_in_schema=False)
def docs():
    return get_swagger_ui_html(openapi_url='/openapi.json',title='VisionCompare AI API',swagger_js_url='/vendor/swagger-ui-bundle.js',swagger_css_url='/vendor/swagger-ui.css',swagger_favicon_url='data:,')

@app.get('/api/health')
def health(): return {'status':'ready','models':[s['name'] for s in MODELS]}

@app.get('/api/benchmark')
def benchmark():
    f=ROOT/'results'/'benchmark.json'
    if f.exists(): return json.loads(f.read_text(encoding='utf-8'))
    return {'status':'not_run','models':[dict(s) for s in MODELS]}

@app.post('/api/predict')
async def predict(file:UploadFile=File(...)):
    data=await file.read(MAX_BYTES+1)
    await file.close()
    if len(data)>MAX_BYTES: raise HTTPException(413,'Please choose an image under 10 MB.')
    if not data: raise HTTPException(400,'Image is empty.')
    try:
        with Image.open(BytesIO(data)) as original:
            if original.width*original.height > Image.MAX_IMAGE_PIXELS: raise HTTPException(413,'Image dimensions are too large.')
            image=original.copy()
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(400,'Could not read the image. Choose JPEG, PNG or WebP.')
    return await run_in_threadpool(compare,image)

# Routes precede the catch-all static mount.
app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
