"""Offline CPU speaker and visible-mouth checks. No identities or embeddings saved."""
from pathlib import Path
from statistics import mean,median
from functools import lru_cache
import json,os,sys,subprocess,math

ROOT=Path(__file__).resolve().parents[2]

def synchrony(samples, active=None, diagnostics=None):
    """Compatibility entry point for uniformly spaced 100 ms samples."""
    if active is None:
        active=[True]*len(samples)
    return _synchrony(samples,active,[i/10 for i in range(len(samples))],
                      diagnostics if diagnostics is not None else {})


def _synchrony(samples,active,times,diagnostics):
    """Compare lip motion with the sound measured over the same frame pair."""
    from bisect import bisect_left
    valid=[i for i,(motion,_) in enumerate(samples) if active[i] and motion is not None]
    diagnostics.update(speech_frames=sum(active),measured_frames=len(valid))
    if len(valid)<16 or len(valid)<.72*sum(active):
        return 'visibility_unclear'
    motion=[max(0,samples[i][0]) for i in valid]
    diagnostics['mouth_median']=round(median(motion),3)
    if median(motion)<1.5:
        return 'little_mouth_motion'
    if not all(math.isfinite(t) for t in times) or any(a>=b for a,b in zip(times,times[1:])):
        return 'sync_unclear'
    energy=[value if active[i] else None for i,(_,value) in enumerate(samples)]
    changes=[None]+[abs(x-y) if x is not None and y is not None and times[i+1]-times[i]<=.16
                    else None for i,(x,y) in enumerate(zip(energy,energy[1:]))]

    def corr(signal,lag,indices):
        # Pair by elapsed time, not by sample number. Neither a silent frame
        # nor an unavailable control counts as evidence for a match.
        pairs=[]
        for i in indices:
            target=times[i]+lag/10
            j=bisect_left(times,target)
            if j and (j==len(times) or target-times[j-1]<times[j]-target):
                j-=1
            if abs(times[j]-target)<=.05 and signal[j] is not None:
                pairs.append((max(0,samples[i][0]),signal[j]))
        if len(pairs)<6:
            return None
        x,y=mean(p[0] for p in pairs),mean(p[1] for p in pairs)
        den=math.sqrt(sum((m-x)**2 for m,a in pairs)*sum((a-y)**2 for m,a in pairs))
        return sum((m-x)*(a-y) for m,a in pairs)/den if den>1e-6 else None

    # A single lucky match across six candidate offsets/signals can dominate
    # a short clip. Compare with phase rotations of the very same observations.
    # These are controls only, never replacements for real timestamps.
    def rotated_control(signal):
        pairs=[(max(0,samples[i][0]),signal[i]) for i in valid if signal[i] is not None]
        if len(pairs)<12:
            return None
        m,a=zip(*pairs)
        mx,ax=mean(m),mean(a)
        x=[v-mx for v in m]
        y=[v-ax for v in a]
        denom=math.sqrt(sum(v*v for v in x)*sum(v*v for v in y))
        if denom<=1e-6:
            return None
        return max(sum(u*v for u,v in zip(x,y[k:]+y[:k]))/denom
                   for k in range(4,len(pairs)-3))

    evidence=[]
    controls_all=[]
    for name,signal in [('energy',energy),('change',changes)]:
        scores={i:corr(signal,i,valid) for i in (0,-1,1,-6,-5,5,6)}
        candidates=[i for i in (0,-1,1) if scores[i] is not None]
        controls=[scores[i] for i in (-6,-5,5,6) if scores[i] is not None]
        cyclic=rotated_control(signal)
        if not candidates or len(controls)<2 or cyclic is None:
            diagnostics[name]={'insufficient_pairs':True}
            continue
        lag=max(candidates,key=scores.get)
        near,far=scores[lag],max(controls)
        halves=[corr(signal,lag,part) for part in (valid[:len(valid)//2],valid[len(valid)//2:])]
        diagnostics[name]=dict(near=round(near,3),offset_ms=lag*100,control=round(far,3),
                               rotated=round(cyclic,3),
                               halves=[round(v,3) if v is not None else None for v in halves])
        controls_all.extend((far,cyclic))
        if all(v is not None and v>0 for v in halves):
            evidence.append((near,name))
    if evidence:
        near,name=max(evidence)
        margin=near-max(controls_all)
        diagnostics.update(best_signal=name,margin=round(margin,3))
        if near>=.28 and margin>.08:
            return 'motion_support'
    return 'sync_unclear'


def _displaced(old,new):
    x,y,w,h=new
    a,b,u,v=old
    return abs(x+w/2-a-u/2)>.6*u or abs(y+h/2-b-v/2)>.6*v


class _FaceTrack:
    """Confirm changes only on successive speech frames, never across a gap."""
    def __init__(self):
        self.box=self.pending=None
        self.multiple=False

    def observe(self,speaking,count,box):
        repeated=self.multiple
        self.multiple=speaking and count>1
        if not speaking or count!=1:
            self.pending=None
            return 'multiple_faces' if repeated and self.multiple else None
        if self.box is not None and _displaced(self.box,box):
            if self.pending is not None and not _displaced(self.pending,box):
                return 'track_changed'
            self.pending=box
            return None
        self.box=box
        self.pending=None
        return 'measure'


def _eye_transform(f):
    # Register to the eyes. Aligning each frame on the mouth itself would
    # cancel jaw movement and translate the cheeks with landmark jitter.
    x,y,x2,y2,nx,ny,mx,my,rx,ry=map(float,f[4:14])
    dx,dy=x2-x,y2-y
    scale=dx*dx+dy*dy
    if scale<19**2 or abs(dx*(ny-y)-dy*(nx-x))<=50:
        return None
    a,b=dx*40/scale,dy*40/scale
    cx,cy=(x+x2)/2,(y+y2)/2
    ax,ay=64-a*cx-b*cy,24+b*cx-a*cy
    mx,my=(mx+rx)/2,(my+ry)/2
    return ((a,b,ax),(-b,a,ay)),(a*mx+b*my+ax,-b*mx+a*my+ay)


def associate(tracks,faces,t):
    choices=[]
    for f in faces:
        x,y,w,h=f[:4]
        options=[]
        for idx,tr in enumerate(tracks):
            a,b,u,v=tr['box']
            if t-tr['time']>.35 or min(u,v,w,h)<=0 or _displaced(tr['box'],f[:4]):
                continue
            if not (.65<w/u<1.55 and .65<h/v<1.55):
                continue
            options.append((math.hypot((x+w/2-a-u/2)/u,(y+h/2-b-v/2)/v),idx))
        options.sort()
        choices.append(options[0][1] if options and (
            len(options)==1 or options[1][0]-options[0][0]>.18) else None)
    return [i if choices.count(i)==1 else None for i in choices]


def track_verdict(results,multiple):
    supported=results.count('motion_support')
    if supported==1:
        return 'motion_support'
    if supported>1:
        return 'multiple_motion'
    if multiple:
        return 'multi_unresolved'
    if len(results)>1:
        return 'track_changed'
    return results[0] if results else 'visibility_unclear'


def dominant_mouth(results):
    """Secondary evidence only: one sustained track, not two competing mouths."""
    candidates = 0
    for label, metrics in results:
        frames = metrics.get('speech_frames', 0)
        measured = metrics.get('measured_frames', 0)
        if label == 'motion_support':
            candidates += 1
            continue
        energy = metrics.get('energy', {})
        halves = energy.get('halves', [])
        if (frames >= 16 and measured >= .8 * frames
                and metrics.get('mouth_median', 0) >= 1.5
                and len(halves) == 2 and all(x is not None and x >= .2 for x in halves)
                and energy['near'] >= .35 and energy['near'] > energy['rotated']
                and energy['near'] - energy['control'] >= .08):
            candidates += 1
        elif measured >= 6 and metrics.get('active_fraction', 0) >= .4:
            return False
    return candidates == 1


def vision(clip,audio,spans,stats):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    model=ROOT/'models/face_detection_yunet_2023mar.onnx'
    if not model.is_file():
        return 'model_missing'
    detector=cv2.FaceDetectorYN_create(str(model),'',(320,320),.75)
    cap=cv2.VideoCapture(str(clip))
    tracks=[]
    active,times=[],[]
    last=None
    multiple=seen=0
    next_s=0
    stats.update(face_frames=0,small_face=0,bad_landmarks=0)
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not 1<=fps<=240:
            return 'bad_fps'
        for i in range(int(13*fps)):
            if not cap.grab():
                break
            pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            t=pts if math.isfinite(pts) and pts>0 else i/fps
            if t+1e-6<next_s:
                continue
            next_s=(int(t*10+1e-6)+1)/10
            ok,img=cap.retrieve()
            if not ok:
                return 'decode_failed'
            # Match the actual interval observed in the image difference.
            left=t if last is None else last
            last=t
            speech_ms=sum(max(0,min(y,t*1000)-max(x,left*1000)) for x,y in spans)
            speaking=(0<t-left<=.17 and speech_ms>=500*(t-left))
            active.append(speaking)
            times.append((left+t)/2)
            pcm=audio[round(left*16000):round(t*16000)]
            rms=float(np.log1p(1000*np.sqrt(np.mean(pcm**2)))) if len(pcm) else 0.
            h,w=img.shape[:2]
            scale=min(1.,640/max(w,h))
            reduced=cv2.resize(img,(round(w*scale),round(h*scale)))
            detector.setInputSize((reduced.shape[1],reduced.shape[0]))
            _,faces=detector.detect(reduced)
            count=0 if faces is None else len(faces)
            multiple+=int(speaking and count>1)
            for tr in tracks:
                tr['frames'].append((None,rms))
            # Compare each visible mouth independently. A missed or ambiguous
            # association breaks frame differencing, never switching mouths.
            if not speaking:
                continue
            visible=[] if faces is None else [f[:14]/scale for f in faces[:6]]
            matches=associate(tracks,visible,t)
            for f,idx in zip(visible,matches):
                if idx is None:
                    if len(tracks)>=18:
                        continue
                    tr=dict(frames=[(None,rms)]*len(active),prev=None,index=-1)
                    tracks.append(tr)
                else:
                    tr=tracks[idx]
                previous=tr['prev'] if tr['index']==len(active)-2 else None
                current=motion=None
                tr.update(box=f[:4],time=t,index=len(active)-1)
                stats['face_frames']+=1
                transform=_eye_transform(f)
                if transform is None:
                    stats['small_face']+=1
                else:
                    matrix,(mx,my)=transform
                    if abs(mx-64)<=22 and 42<=my<=102:
                        seen+=1
                        patch=cv2.warpAffine(img,np.float32(matrix),(128,120))
                        gray=cv2.GaussianBlur(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),(5,5),0)
                        current=(gray,mx,my)
                        if previous is not None:
                            before,bx,by=previous
                            # One shared mouth region for the two registered images.
                            x,y=round((mx+bx)/2),round((my+by)/2)
                            diff=cv2.absdiff(gray,before)
                            cheek=(diff[y-20:y-2,x-34:x-22].mean()+diff[y-20:y-2,x+22:x+34].mean())/2
                            motion=float(diff[y-10:y+11,x-18:x+19].mean()-cheek)
                    else:
                        stats['bad_landmarks']+=1
                tr['prev']=current
                tr['frames'][-1]=(motion,rms)
    finally:
        cap.release()
        stats.update(multiple_frames=multiple,usable_face_frames=seen,speech_frames=sum(active))
    if not seen:
        return 'visibility_unclear' if stats['face_frames'] or multiple else 'no_clear_face'
    if last is None or abs(last-len(audio)/16000)>.35:
        return 'sync_unclear'
    results=[]
    for tr in tracks:
        tr['frames'].extend([(None,0.)]*(len(times)-len(tr['frames'])))
        detail={}
        result=_synchrony(tr['frames'],active,times,detail)
        detail['active_fraction']=round(sum(m is not None and m>=1.5 for m,_ in tr['frames']) /
                                         max(1,detail['measured_frames']),3)
        results.append((result,detail))
    stats['dominant_mouth']=dominant_mouth(results)
    stats['track_count']=len(results)
    stats['supported_tracks']=sum(r=='motion_support' for r,_ in results)
    if results:
        _,detail=max(results,key=lambda pair:(pair[0]=='motion_support',pair[1]['measured_frames']))
        stats.update(detail)
    return track_verdict([r for r,_ in results],multiple)


@lru_cache(maxsize=1)
def encoder():
    import torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    hub=ROOT/'integrated/data/models/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb'
    weights=hub/'snapshots'/(hub/'refs/main').read_text().strip()/'embedding_model.ckpt'
    if not weights.resolve().is_relative_to(hub.resolve()):
        raise ValueError('unsafe model path')
    model=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],
        kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return Fbank(n_mels=80),InputNormalization(norm_type='sentence',std_norm=False),model.eval()


def compare_vectors(vectors):
    if len(vectors)<2:
        return 'insufficient',[]
    turns=[]
    worst=0
    for j,(t,v) in enumerate(vectors):
        for i,(s,u) in enumerate(vectors[:j]):
            distance=1-sum(a*b for a,b in zip(u,v))
            if not math.isfinite(distance):
                return 'invalid',[]
            worst=max(worst,distance)
            if distance>.60 and j-i<=3:
                turns.append((s+t)//2)
    return ('multiple' if worst>.60 else 'unclear' if worst>.40 else 'consistent'),turns


def stable_voice(vectors,stats,window_ms=1500):
    """Compare independent speech windows and require a persistent change."""
    stats['windows']=len(vectors)
    if len(vectors)<2:
        return 'insufficient',[]
    def dist(i,j):
        return 1-sum(a*b for a,b in zip(vectors[i][1],vectors[j][1]))
    pairs=[(i,j,dist(i,j)) for j,(t,_) in enumerate(vectors)
           for i,(s,_) in enumerate(vectors[:j]) if t-s>=window_ms]
    stats['independent_pairs']=len(pairs)
    if not pairs:
        return 'insufficient',[]
    if any(not math.isfinite(d) for _,_,d in pairs):
        return 'invalid',[]
    distances=[d for _,_,d in pairs]
    stats.update(median_distance=round(median(distances),4),max_distance=round(max(distances),4))
    # Look for two internally coherent neighbourhoods, not one extreme pair.
    changes=[]
    for i,j,d in pairs:
        if i==0 or j+1==len(vectors) or d<=.60:
            continue
        if vectors[j][0]-vectors[i][0]>2400:
            continue
        if not all(350<=vectors[k+1][0]-vectors[k][0]<=800 for k in (i-1,j)):
            continue
        if max(dist(i-1,i),dist(j,j+1))>.40:
            continue
        cross=[dist(a,b) for a in (i-1,i) for b in (j,j+1)]
        if min(cross)>.60:
            changes.append((vectors[i][0]+vectors[j][0])//2)
    if changes:
        groups=[]
        for t in sorted(changes):
            if not groups or t-groups[-1][-1]>500:
                groups.append([])
            groups[-1].append(t)
        return 'multiple',[round(median(g)) for g in groups]
    if max(distances)>.60 or median(distances)>.40:
        return 'unclear',[]
    # Short A-B-A exchanges can have matching endpoints while neither
    # interior window has an independent partner. Treat that as inconclusive.
    paired={k for i,j,_ in pairs for k in (i,j)}
    for k in range(1,len(vectors)-1):
        if k not in paired:
            edges=[dist(k,0),dist(k,len(vectors)-1)]
            if not all(map(math.isfinite,edges)):
                return 'invalid',[]
            if min(edges)>.40:
                stats['interior_conflict']=True
                return 'unclear',[]
    # For short clips require evidence from both ends. Never infer a single
    # voice from a pair of nearly identical overlapping samples.
    if any(b[0]-a[0]>1500 for a,b in zip(vectors,vectors[1:])):
        return 'unclear',[]
    return 'consistent',[]


def _diarization_turns(turns):
    # A long turn can contain several shorter turns, so checking adjacent
    # entries alone can miss overlaps between different speakers.
    turns=sorted(turns,key=lambda t:(t[0],t[1]))
    active={}
    changes=[]
    previous=None
    for start,end,label in turns:
        if any(other!=label and min(stop,end)-start>100 for other,stop in active.items()):
            return 'overlap',[]
        active[label]=max(end,active.get(label,0))
        if previous is not None and previous!=label:
            changes.append((active[previous]+start)//2)
        previous=label
    return ('multiple' if changes else 'consistent' if turns else 'insufficient'),changes


def _voice_window(start,spans,width=1500):
    """Select one contiguous speech group. Never stitch across a turn-sized gap."""
    groups=[]
    for x,y in spans:
        a,b=max(start,x),min(y,start+width)
        if a>=b:
            continue
        if not groups or a-groups[-1][-1][1]>=120:
            groups.append([])
        groups[-1].append((a,b))
    def length(group):
        return sum(b-a for a,b in group)
    longest=max(groups,key=length,default=[])
    return longest if length(longest)>=850 else []


def _missed_speech(spans,used):
    """Longest speech fragment left outside every reliable embedding."""
    missed=0
    intervals=sorted(used)
    for x,y in spans:
        for a,b in intervals:
            if b<=x:
                continue
            if a>=y:
                break
            missed=max(missed,a-x)
            x=max(x,b)
        missed=max(missed,y-x)
    return missed


def speech_windows(ms,spans):
    def windows(width,starts):
        return [(s,parts) for s in sorted(set(starts)) if s>=0 and s+width<=ms
                and (parts:=_voice_window(s,spans,width))]
    regular=windows(1500,[*range(0,ms-1499,500),ms-1500])
    if len(regular)>=2 and regular[-1][0]-regular[0][0]>=1500:
        return 1500,regular
    # Shift to actual voice edges, with disjoint endpoints and a middle check.
    a,b=max(0,spans[0][0]),min(ms,spans[-1][1])
    width=min(1500,(b-a)//2)
    if width>=1000:
        small=windows(width,[a,(a+b-width)//2,b-width])
        if len(small)==3 and small[-1][0]-small[0][0]>=width:
            return width,small
    return 1500,regular


def anchored_support(audio, spans, embed, stats):
    """Two disjoint ends plus a middle comparison. No splicing across silence."""
    a, b = spans[0][0], min(spans[-1][1],len(audio)//16)
    if not 2000 <= b-a <= 4500 or any(c-y>400 for (_,y),(c,_) in zip(spans,spans[1:])):
        return
    mid=(a+b)//2
    windows=((a,mid),(mid,b),((a+mid)//2,(mid+b)//2))
    vectors=[]
    for start,end in windows:
        voiced=sum(max(0,min(y,end)-max(x,start)) for x,y in spans)
        if voiced<850 or voiced<.70*(end-start):
            return
        vec=embed(audio[start*16:end*16])
        if vec is None:
            return
        vectors.append(vec)
    sims=[sum(x*y for x,y in zip(vectors[i],vectors[j])) for i,j in ((0,1),(0,2),(1,2))]
    if all(math.isfinite(x) for x in sims):
        stats['anchored_similarity']=[round(x,4) for x in sims]


def speaker_support(info):
    """Advisory screening. Never turn a speaker change or model failure into a pass."""
    voice=info.get('voice')
    if voice not in ('unclear','insufficient') or info.get('turns') or info.get('background')=='high':
        return False
    if info.get('engine')!='speechbrain-ecapa':
        return False
    metrics=info.get('voice_metrics',{})
    sims=metrics.get('anchored_similarity',[])
    if (len(sims)!=3 or not all(math.isfinite(v) for v in sims)
            or metrics.get('interior_conflict') or metrics.get('max_distance',0)>.60
            or min(sims[1:])<.55):
        return False
    if sims[0]>=.50:
        return True
    return (sims[0]>=.40 and info.get('visual_metrics',{}).get('dominant_mouth',False)
            and info.get('vision') in ('motion_support','multi_unresolved','sync_unclear'))


def _torch_threads():
    raw = os.environ.get('EMOLABEL_AV_THREADS', '').strip()
    if raw.isascii() and raw.isdigit():
        return max(1, min(8, int(raw)))
    return min(4, max(2, (os.cpu_count() or 4) // 4))


def voice(audio,spans,stats):
    import torch
    torch.set_num_threads(_torch_threads())
    if (ROOT/'models/pyannote/config.yaml').is_file():
        out=diarizer()({'waveform':torch.from_numpy(audio.copy())[None],'sample_rate':16000})
        diar=getattr(out,'speaker_diarization',out)
        turns=[(round(s.start*1000),round(s.end*1000),label)
               for s,_,label in diar.itertracks(yield_label=True) if s.duration>=.25]
        return _diarization_turns(turns)
    import numpy as np
    if not spans:
        return 'insufficient',[]
    spans=sorted(spans)
    used=[]
    features,normalize,model=encoder()
    vectors=[]
    ms=len(audio)//16
    width,windows=speech_windows(ms,spans)
    stats['window_ms']=width
    def embed(samples):
        data=torch.from_numpy(samples.copy())[None]
        spec=normalize(features(data),torch.ones(1))
        emb=model(spec).flatten()
        if not torch.isfinite(emb).all() or emb.norm().item()<1e-8:
            return None
        return (emb/emb.norm()).tolist()

    with torch.inference_mode():
        for start,parts in windows:
            used.extend(parts)
            vec=embed(np.concatenate([audio[x*16:y*16] for x,y in parts]))
            if vec is None:
                return 'invalid',[]
            vectors.append((start+width//2,vec))
    outcome,changes=stable_voice(vectors,stats,width)
    stats['missed_speech_ms']=_missed_speech(spans,used)
    if outcome=='consistent' and stats['missed_speech_ms']>=250:
        outcome='unclear'
    if outcome in ('unclear','insufficient') and not changes:
        with torch.inference_mode():
            anchored_support(audio,spans,embed,stats)
    return outcome,changes


@lru_cache(maxsize=1)
def diarizer():
    from pyannote.audio import Pipeline
    return Pipeline.from_pretrained(str(ROOT/'models/pyannote/config.yaml'))


def background(levels, spans):
    # Compare 50 ms RMS blocks inside speech vs fully outside. This cannot
    # distinguish soundtrack, room noise and other speakers.
    on,off=[],[]
    for i,value in enumerate(levels):
        a,b=50*i,50*(i+1)
        if any(x<=a and b<=y for x,y in spans):
            on.append(value)
        elif not any(x<b and y>a for x,y in spans):
            off.append(value)
    if len(on)<10 or len(off)<6:
        return 'unmeasured'
    return 'high' if median(off)>.01 and median(off)>.6*median(on) else 'normal'


def analyze(clip,spans):
    import numpy as np
    result=subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(clip),'-t','13',
        '-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],
        capture_output=True,timeout=25,check=True)
    audio=np.frombuffer(result.stdout,dtype='<f4')
    if len(audio)<16000 or not np.isfinite(audio).all():
        raise ValueError('invalid audio')
    blocks=audio[:len(audio)//800*800].reshape(-1,800)
    levels=np.sqrt(np.mean(blocks**2,axis=1)).tolist()
    info={'speaker_verified':False,'turns':[],'background':background(levels,spans),
          'engine':'pyannote-local' if (ROOT/'models/pyannote/config.yaml').is_file() else 'speechbrain-ecapa'}
    try:
        info['vision']=vision(clip,audio,spans,info.setdefault('visual_metrics',{}))
    except Exception as exc:
        info.update(vision='failed',vision_error=type(exc).__name__)
    try:
        info['voice'],info['turns']=voice(audio,spans,info.setdefault('voice_metrics',{}))
    except Exception as exc:
        info.update(voice='unavailable',voice_error=type(exc).__name__)
    info['speech_ms']=sum(y-x for x,y in spans)
    info['single_voice_support']=speaker_support(info)
    return info


if __name__=='__main__':
    for line in sys.stdin:
        try:
            request=json.loads(line)
            answer=analyze(Path(request['clip']),request['spans'])
        except Exception as exc:
            answer=dict(vision='failed',voice='failed',error=type(exc).__name__,turns=[])
        print('AV_RESULT '+json.dumps(answer,allow_nan=False),flush=True)
