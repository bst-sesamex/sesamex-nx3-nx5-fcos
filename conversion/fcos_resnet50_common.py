import numpy as np, cv2
MEAN=np.array([0.485,0.456,0.406],np.float32)*255; STD=np.array([0.229,0.224,0.225],np.float32)*255
# torchvision COCO category ids (91-class index == COCO category_id)
STRIDES=[8,16,32,64,128]
def preprocess(path,S=640):
    im=cv2.imread(path); h,w=im.shape[:2]; r=min(S/h,S/w)
    nh,nw=int(round(h*r)),int(round(w*r))
    im=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)[:,:,::-1].astype(np.float32)
    out=np.zeros((S,S,3),np.float32); out[:nh,:nw]=(im-MEAN)/STD   # pad = 0 after normalisation (= mean colour), top-left
    return out.transpose(2,0,1)[None], r, (h,w)
def nms(b,s,thr):
    o=s.argsort()[::-1]; keep=[]
    x1,y1,x2,y2=b.T; a=(x2-x1)*(y2-y1)
    while o.size:
        i=o[0]; keep.append(i)
        xx1=np.maximum(x1[i],x1[o[1:]]);yy1=np.maximum(y1[i],y1[o[1:]]);xx2=np.minimum(x2[i],x2[o[1:]]);yy2=np.minimum(y2[i],y2[o[1:]])
        inter=np.clip(xx2-xx1,0,None)*np.clip(yy2-yy1,0,None)
        o=o[1:][inter/(a[i]+a[o[1:]]-inter)<=thr]
    return keep
sig=lambda x:1/(1+np.exp(-x))
def decode(outs,r,hw,S=640,score_thr=0.05,topk=1000,nms_thr=0.6,maxdet=100):
    """outs: 15 arrays NCHW (cls,reg,ctr per level). returns boxes xyxy in original image px, scores, labels (91-idx)."""
    B=[];Sc=[];L=[]
    for i,st in enumerate(STRIDES):
        cl,rg,ct=[np.asarray(o,np.float32)[0] for o in outs[3*i:3*i+3]]
        C,H,W=cl.shape
        sc=np.sqrt(sig(cl.transpose(1,2,0).reshape(-1,C))*sig(ct.transpose(1,2,0).reshape(-1,1))).ravel()
        idx=np.nonzero(sc>score_thr)[0]
        if idx.size>topk: idx=idx[np.argsort(-sc[idx])[:topk]]
        else: idx=idx[np.argsort(-sc[idx])]
        a=idx//C; lab=idx%C
        ys,xs=a//W,a%W
        reg=rg.transpose(1,2,0).reshape(-1,4)[a]*st
        cx=xs*st; cy=ys*st   # torchvision anchor centre = grid index * stride
        bx=np.stack([cx-reg[:,0],cy-reg[:,1],cx+reg[:,2],cy+reg[:,3]],1)
        B.append(bx);Sc.append(sc[idx]);L.append(lab)
    B=np.concatenate(B);Sc=np.concatenate(Sc);L=np.concatenate(L)
    B[:,0::2]=B[:,0::2].clip(0,S);B[:,1::2]=B[:,1::2].clip(0,S)
    if len(B)==0: return B,Sc,L
    off=L[:,None].astype(np.float32)*(S+1)
    keep=nms(B+off,Sc,nms_thr)[:maxdet]
    B=B[keep]/r; B[:,0::2]=B[:,0::2].clip(0,hw[1]); B[:,1::2]=B[:,1::2].clip(0,hw[0])
    return B,Sc[keep],L[keep]
