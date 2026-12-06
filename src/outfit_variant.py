"""Color and texture measurements for a pair of visually similar outfits."""
import cv2
import numpy as np

S=64
X,Y=np.meshgrid((np.arange(S)+.5)/S,(np.arange(S)+.5)/S)
CENTRAL=np.exp(-.5*np.square((X-.5)/np.clip(.19+.24*(Y-.16),.12,.31))).astype("f4")
RANGES=((.14,.35),(.27,.49),(.40,.63),(.55,.79),(.68,.92),(.32,.78))
BANDS=np.asarray([(Y>=a)&(Y<b) for a,b in RANGES],"f4")
HOG_BANDS=np.asarray([band*((X>=a)&(X<b)) for band in BANDS for a,b in ((.18,.52),(.48,.82))],"f4")
HEAD=(Y>.045)&(Y<.27)&(X>.26)&(X<.74)
AC=np.asarray([-.08,.00,.075,.15,.23,.31],"f4")
BC=np.asarray([-.33,-.23,-.13,-.03,.07],"f4")
LC=np.asarray([.1,.4,.7],"f4")
HC=(np.arange(6)*np.pi/6).astype("f4")


def chroma_histogram(a, b, weights, totals):
    left = np.square((a[None] - AC[:, None, None]) / .056)
    right = np.square((b[None] - BC[:, None, None]) / .066)
    cells = np.exp(-.5 * (left[:, None] + right[None])).reshape(len(AC) * len(BC), S * S)
    return (weights @ cells.T) / (totals[:, None] + .001)


def describe_variant(crop):
    im=cv2.resize(crop,(S,S),interpolation=cv2.INTER_AREA)
    u=im.astype("f4")/255
    l,a,b=cv2.cvtColor(u,cv2.COLOR_RGB2Lab).transpose(2,0,1)/100
    red,green,blue=u.transpose(2,0,1)
    vmax=u.max(2)
    sat=(vmax-u.min(2))/np.maximum(vmax,.01)
    hair=HEAD & (l<.46) & (l>.04) & (a>.035) & (b<-.035)
    skin=HEAD & (l>.58) & (a>.01) & (a<.38) & (b>.025) & (b<.45)
    anchors=[(float(np.median(a[k])),float(np.median(b[k]))) if k.sum()>14 else t
             for k,t in ((hair,(.10,-.17)),(skin,(.11,.11)))]
    choice=np.clip((l-.30)/.27,.025,1)*np.clip((blue-red+.035)/.13,.08,1)
    weights=(BANDS*CENTRAL*choice).reshape(len(RANGES),-1)
    totals=weights.sum(1)
    chroma = chroma_histogram(a, b, weights, totals)
    relatives = [chroma_histogram(a - ca + .10, b - cb - .17, weights, totals) for ca, cb in anchors]
    power=np.clip(1-abs(l[None]-LC[:,None,None])/.22,0,1).reshape(len(LC),-1)
    amount=weights@power.T+.01
    numerator=np.stack([weights@(power*(diff).ravel()).T for diff in (red-green,blue-green,sat)],2)
    intensities = numerator / amount[:, :, None]
    coverage = (amount / (totals[:, None] + .01))[:, :, None]
    relatives.append(np.concatenate((intensities, coverage), axis=2).reshape(len(RANGES), -1))
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype("f4")/255
    mag,theta=cv2.cartToPolar(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    theta=np.fmod(theta,np.pi)[None]
    bins=np.maximum(0,1-abs(((theta-HC[:,None,None]+np.pi/2)%np.pi-np.pi/2)/(np.pi/6)))
    hog=(HOG_BANDS*mag*CENTRAL).reshape(len(HOG_BANDS),-1)@bins.reshape(len(HC),-1).T
    hog=hog/(hog.sum(1,keepdims=True)+.1)
    return np.concatenate((chroma.ravel(),np.concatenate(relatives,1).ravel(),hog.ravel()))

