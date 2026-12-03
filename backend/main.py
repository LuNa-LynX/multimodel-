from pathlib import Path
import json,uuid
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from .database import init_db,save_analysis,recent_analyses
from .schemas import TextRequest,RetrievalRequest
from .services.text_service import analyze_text
from .services.image_service import analyze_image,vqa
from .services.audio_service import transcribe_audio
from .services.video_service import analyze_video
from .services.retrieval_service import search_images,zero_shot_image
from .services.fusion_service import fuse_modalities
ROOT=Path(__file__).resolve().parent.parent; FRONTEND=ROOT/'frontend'; UPLOADS=ROOT/'uploads'; DATASET=ROOT/'data'/'images'
for p in [UPLOADS/'images',UPLOADS/'audio',UPLOADS/'video',UPLOADS/'results',DATASET]:p.mkdir(parents=True,exist_ok=True)
app=FastAPI(title='Multi-Modal NLP System',version='1.0.0'); app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
app.mount('/uploads',StaticFiles(directory=UPLOADS),name='uploads'); app.mount('/dataset/images',StaticFiles(directory=DATASET),name='dataset-images'); app.mount('/static',StaticFiles(directory=FRONTEND),name='static'); init_db()
ALLOWED = {
    'image': {'.jpg', '.jpeg', '.png', '.webp'},
    'audio': {'.wav', '.mp3', '.m4a', '.ogg', '.flac', '.webm'},
    'video': {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
}

MAX_BYTES = 200 * 1024 * 1024


def save_upload(upload, cat):
    ext = Path(upload.filename or "").suffix.lower()

    if ext not in ALLOWED[cat]:
        raise HTTPException(
            400,
            f"Unsupported {cat} file type: {ext}"
        )

    folder_map = {
        "image": "images",
        "audio": "audio",
        "video": "video"
    }

    folder = UPLOADS / folder_map[cat]
    folder.mkdir(parents=True, exist_ok=True)

    name = f"{uuid.uuid4().hex}{ext}"
    path = folder / name

    total = 0

    try:
        # Save the upload
        with open(path, "wb") as out:
            while True:
                chunk = upload.file.read(1024 * 1024)

                if not chunk:
                    break

                total += len(chunk)

                # Stop if file is too large
                if total > MAX_BYTES:
                    raise HTTPException(
                        413,
                        f"File is larger than {MAX_BYTES // (1024 * 1024)} MB."
                    )

                out.write(chunk)

        # Close the uploaded temporary file
        upload.file.close()

        return path

    except HTTPException:
        # The 'with open()' block has already closed our output file.
        # Now it is safe to remove it.
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            pass

        raise

    except Exception as e:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            pass

        raise HTTPException(
            500,
            f"Could not save uploaded file: {e}"
        )

    finally:
        try:
            upload.file.close()
        except Exception:
            pass

@app.get('/')
def home():return FileResponse(FRONTEND/'index.html')
@app.get('/api/health')
def health():return {'status':'ok','project':'Multi-Modal NLP System'}
@app.post('/api/analyze/text')
def text_api(r:TextRequest):
    x=analyze_text(r.text);save_analysis('text',None,json.dumps(x));return x
@app.post('/api/analyze/image')
def image_api(file:UploadFile=File(...)):
    p=save_upload(file,'image');x=analyze_image(str(p));x['url']=f'/uploads/images/{p.name}';save_analysis('image',file.filename,json.dumps(x));return x
@app.post('/api/analyze/audio')
def audio_api(file:UploadFile=File(...)):
    p=save_upload(file,'audio');x=transcribe_audio(str(p));x['url']=f'/uploads/audio/{p.name}';save_analysis('audio',file.filename,json.dumps(x));return x
@app.post('/api/analyze/video')
def video_api(file:UploadFile=File(...)):
    p=save_upload(file,'video');x=analyze_video(str(p));x['url']=f'/uploads/video/{p.name}';save_analysis('video',file.filename,json.dumps(x));return x
@app.post('/api/vqa')
def vqa_api(file:UploadFile=File(...),question:str=Form(...)):
    p=save_upload(file,'image');x=vqa(str(p),question);x['url']=f'/uploads/images/{p.name}';return x
@app.post('/api/retrieve')
def retrieve_api(r:RetrievalRequest):return {'query':r.query,'results':search_images(r.query,r.top_k)}
@app.post('/api/zero-shot')
def zero_api(file:UploadFile=File(...),labels:str=Form(...)):
    p=save_upload(file,'image')
    try: ls=json.loads(labels); ls=ls if isinstance(ls,list) else [x.strip() for x in labels.split(',') if x.strip()]
    except Exception:ls=[x.strip() for x in labels.split(',') if x.strip()]
    if len(ls)<2:raise HTTPException(400,'Provide at least two labels.')
    x=zero_shot_image(str(p),ls);x['url']=f'/uploads/images/{p.name}';return x
@app.post('/api/multimodal')
def multimodal_api(text:str=Form(default=''),image:UploadFile|None=File(default=None),audio:UploadFile|None=File(default=None),video:UploadFile|None=File(default=None)):
    ir=ar=vr=None
    if image and image.filename:
        p=save_upload(image,'image');ir=analyze_image(str(p));ir['url']=f'/uploads/images/{p.name}'
    if audio and audio.filename:
        p=save_upload(audio,'audio');ar=transcribe_audio(str(p));ar['url']=f'/uploads/audio/{p.name}'
    if video and video.filename:
        p=save_upload(video,'video');vr=analyze_video(str(p));vr['url']=f'/uploads/video/{p.name}'
    if not text and not ir and not ar and not vr:raise HTTPException(400,'Provide at least one modality.')
    x=fuse_modalities(text or None,ir,ar,vr);save_analysis('multimodal',None,json.dumps(x));return x
@app.get('/api/history')
def history():return {'items':recent_analyses()}
