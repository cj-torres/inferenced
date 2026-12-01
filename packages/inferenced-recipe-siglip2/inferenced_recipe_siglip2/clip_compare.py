"""Verify all projections and all cross-modal pairs against native CLIPModel."""
from pathlib import Path
import time
import numpy as np

from system_inference.appliance.media import Context
from system_inference.protocol import Fault


def compare(pipeline,kind,reference,fixtures):
    if reference.get('kind')!=kind:
        raise Fault('VALIDATION_FAILED','CLIP reference checkpoint differs from the requested recipe')
    from PIL import Image
    started=time.monotonic()
    pipeline.context=Context(started+180)
    paths={n:Path(fixtures)/n for n in reference['images']}
    image_items=[{'parts':[{'type':'image','blob_id':n}]} for n in reference['images']]
    text_items=[{'parts':[{'type':'text','text':t}]} for t in reference['texts']]
    if len(image_items)!=3 or len(text_items)!=6:
        raise Fault('VALIDATION_FAILED','CLIP reference fixtures are missing')
    pixel_error=0.
    for i,path in enumerate(paths.values()):
        with Image.open(path) as im:
            actual=pipeline.pixels(im.convert('RGB'))[0]
        pixel_error=max(pixel_error,float(np.abs(actual-np.asarray(reference['pixels'][i],np.float32)).max()))
    if pixel_error>1e-6 or [pipeline.tokens(t)[0].tolist() for t in reference['texts']]!=reference['tokens']:
        raise Fault('VALIDATION_FAILED','CLIP preprocessing differs from the reference')
    vectors=[]
    for items, key in [(text_items,'text_embeddings'),(image_items,'image_embeddings')]:
        embedding=pipeline.process({'task':'embedding','input':{'items':items}},paths)
        a,b=np.asarray(embedding['vectors']),np.asarray(reference[key])
        if a.shape!=b.shape or a.shape!=(len(items),pipeline.settings['dimension']) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise Fault('VALIDATION_FAILED','CLIP projection shape or values differ')
        error=float(np.abs(a-b).max())
        if error>2e-4 or not np.allclose(np.linalg.norm(a,axis=1),1,rtol=0,atol=1e-5):
            raise Fault('VALIDATION_FAILED','CLIP normalized embeddings differ from native CLIPModel')
        vectors.append(error)
    expected=np.asarray(reference['scores'])
    scores=[]
    for queries,candidates,baseline in [(image_items,text_items,expected),(text_items,image_items,expected.T)]:
        observed=[pipeline.process({'task':'scoring','input':{'query':q,'candidates':candidates}},paths)['scores'] for q in queries]
        values=np.asarray(observed)
        if values.shape!=baseline.shape or not np.isfinite(values).all() or not np.isfinite(baseline).all():
            raise Fault('VALIDATION_FAILED','CLIP score shape or values differ')
        scores.append(float(np.abs(values-baseline).max()))
    if max(scores)>2e-3:
        raise Fault('VALIDATION_FAILED','CLIP scaled scores differ from native CLIPModel')
    return {'cases':len(text_items)+len(image_items),'cross_modal_output_scores':2*expected.size,
            'maximum_absolute_error':max(scores),'maximum_embedding_error':max(vectors),'maximum_pixel_error':pixel_error,
            'reference_engine':reference['reference'],'inference_ms':(time.monotonic()-started)*1000/(2*expected.size),
            'effective_placement':{k:backend.verify_placement() for k,backend in pipeline.sessions.items()}}
