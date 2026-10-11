"""Register visible scenery to a static game map without reading process memory."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

MAP_REFERENCES={'f1001':'rageabyss','f1002':'snakebog','f1003':'dim-mine',
                'f1004':'moonclaw','f1005':'labregan'}


def map_family(catalog_id):
    base=catalog_id[2:] if catalog_id.startswith('S_') else catalog_id
    return base if base in MAP_REFERENCES else None


@dataclass
class MapView:
    screen_to_map: np.ndarray
    walkable: np.ndarray
    inliers: int
    error: float
    background: np.ndarray | None = None
    method: str = 'global'
    scenery_points: np.ndarray | None = None


def registration_mask(size, panel, image=None):
    """Use scenery, including walls, while excluding moving interface elements."""
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    mask[round(.16*h):round(.76*h), :] = 255
    # Scenery above the boss HUD stays visible in flat arenas where the party
    # and DG Goal cover most floor features. This strip excludes Leave, Team,
    # the minimap and the entire large boss health display below it.
    mask[:round(.07*h),round(.20*w):round(.66*w)] = 255
    if image is not None:
        from .combat_panel import boss_bar
        if not boss_bar(image):
            mask[:round(.16*h),round(.20*w):round(.66*w)] = 255
    mask[:round(.43*h), round(.66*w):] = 0
    mask[round(.43*h):round(.54*h), :round(.16*w)] = 0
    mask[round(.29*h):round(.41*h), round(.80*w):] = 0
    mask[round(.55*h):, round(.77*w):] = 0
    if panel is not None:
        left, top, right, bottom = [round(v*(w if i % 2 == 0 else h)) for i, v in enumerate(panel)]
        mask[max(0, top-55):min(h, bottom+15), :min(w, right+15)] = 0
    return mask


def sparse_scenery(gray,mask):
    """Broad patch recovery helps plain floors, but delays textured scenes."""
    visible=mask>0
    count=int(visible.sum())
    if not count:return False
    edges=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))>40
    return np.count_nonzero(edges&visible)<count*.20


def valid_transform(source, target, matrix, inliers):
    """Require a well-supported, unrotated camera fit in several parts of the view."""
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None
    selected = inliers.ravel().astype(bool)
    count = int(selected.sum())
    if count < 18 or count < len(source)*.45:
        return None
    a, b = matrix[0, 0], matrix[1, 0]
    scale = math.hypot(a, b)
    if not .35 <= scale <= 3.0 or abs(math.degrees(math.atan2(b, a))) > 1.0:
        return None
    points = source[selected]
    if np.ptp(points[:, 0]) < 130 or np.ptp(points[:, 1]) < 150:
        return None
    projected = points @ matrix[:, :2].T + matrix[:, 2]
    error = float(np.median(np.linalg.norm(projected-target[selected], axis=1))/scale)
    if error > 2.5:
        return None
    return count, error


def project_walkable(grid, cell_size, world_size, matrix, size):
    """Project collision cells, clipping the partial cells at the map boundary."""
    w, h = size
    matrix=np.asarray(matrix,dtype=np.float32)
    xx=np.arange(w,dtype=np.float32)[None,:]
    result = np.zeros((h, w), np.uint8)
    # Bound temporary arrays while preserving the original float32 operation
    # order, cell-size scalar promotion and exact collision-cell boundaries.
    for start in range(0,h,128):
        yy=np.arange(start,min(h,start+128),dtype=np.float32)[:,None]
        mx = matrix[0, 0]*xx + matrix[0, 1]*yy + matrix[0, 2]
        my = matrix[1, 0]*xx + matrix[1, 1]*yy + matrix[1, 2]
        cx = np.floor(mx/cell_size[0]).astype(np.int32)
        cy = np.floor(my/cell_size[1]).astype(np.int32)
        valid = ((mx >= 0) & (my >= 0) & (mx < world_size[0]) & (my < world_size[1]) &
                 (cx >= 0) & (cy >= 0) & (cx < grid.shape[1]) & (cy < grid.shape[0]))
        stripe=result[start:start+128]
        stripe[valid] = grid[cy[valid], cx[valid]].astype(np.uint8)*255
    return result


class MapNavigator:
    def __init__(self, path):
        from pathlib import Path
        path=Path(path)
        with np.load(path, allow_pickle=False) as data:
            self.points = data['points'].astype(np.float32)
            self.descriptors = data['descriptors'].astype(np.float32)
            self.grid = data['walkable'].astype(bool)
            self.cell_size = data['cell_size']
            self.world_size = data['world_size']
            contrast=float(data['contrast_threshold']) if 'contrast_threshold' in data else .04
        from PIL import Image
        colour_path=path.with_name(path.stem+'-colour.webp')
        self.colour=np.asarray(Image.open(colour_path).convert('RGB')) if colour_path.exists() else None
        self.detector = cv2.SIFT_create(nfeatures=5000 if contrast<.04 else 2600, contrastThreshold=contrast)
        self.full_detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=contrast)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=50))
        self.matcher.add([self.descriptors])
        self.matcher.train()
        self.hint=None
        self.hint_at=0.
        self.region=None
        self.regional_detector=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.012)
        self.tracking=None
        self.tracking_at=0.
        self.coordinate_reference=None
        self.coordinate_proposal=None

    def reset(self):
        self.hint=None
        self.region=None
        self.tracking=None
        self.coordinate_proposal=None

    def regional_reference(self,size):
        if self.hint is None or self.colour is None or time.monotonic()-self.hint_at>3: return None
        w,h=size
        corners=np.float32([[0,0,1],[w,0,1],[0,h,1],[w,h,1]])@self.hint.T
        center=corners.mean(axis=0)
        if self.region is not None and np.linalg.norm(center-self.region[0])<100:
            return self.region[1:]
        scale=np.array([self.colour.shape[1],self.colour.shape[0]])/self.world_size
        lo=np.maximum(0,np.floor((corners.min(axis=0)-300)*scale).astype(int))
        hi=np.minimum([self.colour.shape[1],self.colour.shape[0]],np.ceil((corners.max(axis=0)+300)*scale).astype(int))
        if np.any(hi-lo<64): return None
        crop=cv2.cvtColor(self.colour[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_RGB2GRAY)
        keys,descriptors=cv2.SIFT_create(nfeatures=8000,contrastThreshold=.012).detectAndCompute(crop,None)
        if descriptors is None or len(keys)<18:return None
        points=(np.float32([k.pt for k in keys])+lo)/scale
        matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=50))
        matcher.add([descriptors]);matcher.train()
        self.region=(center,points,matcher)
        return points,matcher

    def follow_registered(self,image,view):
        """Carry verified scenery forward without renewing its asset-match age."""
        points=getattr(view,'scenery_points',None)
        if points is None or self.tracking is None:return
        points=np.asarray(points,dtype=np.float32)
        self.tracking=(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),points,
                       points@view.screen_to_map[:,:2].T+view.screen_to_map[:,2])
        self.hint=view.screen_to_map.copy();self.hint_at=time.monotonic()
        # tracking_at remains the time of the last match to the map asset.

    def locate(self, image, panel, prefer_recent=False, prefer_features=False):
        from .leader import read_coordinates
        cell=read_coordinates(image)
        # Coordinates propose camera translation only. Every proposal still
        # needs independent map texture/edge verification below before use.
        if cell is not None and self.coordinate_reference is not None:
            previous,transform=self.coordinate_reference
            proposal=(tuple(cell),tuple(previous),transform.tobytes())
            if proposal!=self.coordinate_proposal and (self.hint is None or time.monotonic()-self.hint_at>3 or np.linalg.norm(np.asarray(cell)-previous)>2):
                self.hint=transform.copy()
                self.hint[:,2]+=(np.asarray(cell)-previous)*self.cell_size
                self.hint_at=time.monotonic()
                # A failed proposal must age normally. Refreshing its clock on
                # every identical coordinate read suppresses global recovery.
                self.coordinate_proposal=proposal
        gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
        self.current_cell=cell
        mask = registration_mask(image.size, panel, image)
        tracked=self.track(gray,mask)
        if tracked is not None:
            # Renew map-asset anchors before the optical track expires. Waiting
            # for failure can leave the scanner without scenery throughout a
            # brief warning, especially when effects cover the last survivors.
            if time.monotonic()-self.tracking_at>=1.0:
                refreshed=self.match_scenery(gray,mask)
                if refreshed is not None:
                    matrix,quality=refreshed
                    return self.project(matrix,quality,image.size,'scenery')
            matrix,quality=tracked
            return self.project(matrix,quality,image.size,'tracked')
        patched=self.match_scenery(gray,mask)
        # The warning worker needs a fresh absolute reference after optical
        # tracking fails. A small-frame feature match can recover textured
        # scenery while a broad faint-patch search is still unsuccessful.
        # This changes search order only: use the same asset descriptors,
        # ratio test and distributed transform checks as normal discovery.
        # Other callers keep their existing patch-first recovery order.
        feature_attempted=prefer_features and patched is None
        if feature_attempted:
            recovered=self.match_features(gray,mask,.6,self.detector,self.points,self.matcher,'global')
            if recovered is not None:
                matrix,quality=recovered
                return self.project(matrix,quality,image.size,'global')
        if patched is None:patched=self.match_scenery(gray,mask,faint=True)
        if patched is not None:
            matrix,quality=patched
            return self.project(matrix,quality,image.size,'scenery')
        # A transient actor/effect can obscure the current capture. Let the
        # video worker try a newer frame before starting slow global discovery.
        # This returns no pose; it does not reuse the hint as a verified view.
        # Only a recent match to the map asset can justify that short retry.
        # Optical flow and unverified coordinate proposals also update hint_at;
        # using it here creates a blind interval when their reference expires.
        if prefer_recent and self.tracking is not None and time.monotonic()-self.tracking_at<.75:
            return None
        # Small frames closely match the reference feature scale. Full-size fallback
        # handles zoom changes and scenes whose small features disappear on resize.
        regional=self.regional_reference(image.size)
        attempts=[]
        if regional is not None: attempts.append((.6,self.regional_detector,*regional,'regional'))
        if not feature_attempted:
            attempts.append((.6,self.detector,self.points,self.matcher,'global'))
        attempts.append((1.0,self.full_detector,self.points,self.matcher,'global'))
        for factor,detector,reference,matcher,method in attempts:
            recovered=self.match_features(gray,mask,factor,detector,reference,matcher,method)
            if recovered is None:continue
            matrix,quality=recovered
            return self.project(matrix,quality,image.size,method)
        self.tracking=None
        return None

    def match_features(self,gray,mask,factor,detector,reference,matcher,method):
        """Match this frame to asset features using the normal discovery guards."""
        small=cv2.resize(gray,None,fx=factor,fy=factor)
        small_mask=cv2.resize(mask,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
        keys,descriptors=detector.detectAndCompute(small,small_mask)
        if descriptors is None or len(keys)<18:return None
        pairs=matcher.knnMatch(descriptors,k=2)
        good=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
        if len(good)<18:return None
        source=np.float32([keys[m.queryIdx].pt for m in good])/factor
        target=reference[[m.trainIdx for m in good]]
        matrix,inliers=cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
            ransacReprojThreshold=4,maxIters=2000,confidence=.995)
        quality=valid_transform(source,target,matrix,inliers)
        if quality is None:return None
        if method=='regional':
            center=np.array([gray.shape[1]/2,gray.shape[0]/2,1.])
            if np.linalg.norm((matrix-self.hint)@center)>300:return None
        self.hint=matrix.copy();self.hint_at=time.monotonic()
        selected=inliers.ravel().astype(bool)
        self.tracking=(gray,source[selected],target[selected])
        self.tracking_at=time.monotonic()
        return matrix,quality

    def match_scenery(self,gray,mask,faint=False):
        """Recover translation from independent patches of the actual map asset.

        Sparse floors can lose SIFT keypoints while larger scenery patches stay
        unambiguous. Each recovery matches the map again, not a previous game
        frame. Distributed patches must agree on translation and pass a dense
        edge comparison; a three-patch fit needs stronger individual matches.
        """
        if self.hint is None or self.colour is None or time.monotonic()-self.hint_at>3:
            return None
        h,w=gray.shape
        colour_matrix=self.hint*np.array([self.colour.shape[1]/self.world_size[0],
                                         self.colour.shape[0]/self.world_size[1]])[:,None]
        background=cv2.cvtColor(cv2.warpAffine(self.colour,colour_matrix,(w,h),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP),cv2.COLOR_RGB2GRAY)
        full_gray=gray
        full_keys=cv2.goodFeaturesToTrack(background,90,.02,45,mask=mask)
        if faint:
            # Flat arenas have faint cracks that the wall-dominated corner
            # threshold misses. Search additional asset patches only after
            # ordinary registration fails; keep every matching/fit guard.
            extra=cv2.goodFeaturesToTrack(background,300,.0002,25,mask=mask)
            seeds=[] if full_keys is None else list(full_keys.reshape(-1,2))
            for point in extra.reshape(-1,2) if extra is not None else ():
                if not seeds or np.linalg.norm(np.asarray(seeds)-point,axis=1).min()>=20:seeds.append(point)
            if seeds:full_keys=np.float32(seeds).reshape(-1,1,2)
        size=(round(w*.5),round(h*.5))
        screen_scale=np.array([w/size[0],h/size[1]])
        gray=cv2.resize(gray,size,interpolation=cv2.INTER_AREA)
        background=cv2.resize(background,size,interpolation=cv2.INTER_AREA)
        permitted=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)
        h,w=gray.shape
        # Entering a flat arena can move the camera more than the normal
        # 100px patch window before optical tracking recovers. The fallback
        # searches up to 500px, still requiring unique distributed patches,
        # consistent translation and dense agreement with the actual map.
        # Textured scenery has a quicker SIFT recovery below. Searching its
        # hundreds of patches across the full viewport can consume the whole
        # early flash before publishing a fresh reference (Vexis).
        radius,search=16,250 if faint and sparse_scenery(full_gray,mask) else 50
        keys=full_keys/screen_scale if full_keys is not None else None
        if keys is None:return None
        matches=[]
        for x,y in keys.reshape(-1,2).astype(int):
            if not radius<=x<w-radius or not radius<=y<h-radius:
                continue
            template=background[y-radius:y+radius+1,x-radius:x+radius+1]
            left,top=max(0,x-radius-search),max(0,y-radius-search)
            right,bottom=min(w,x+radius+search+1),min(h,y+radius+search+1)
            region=gray[top:bottom,left:right]
            scores=cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(px,py)=cv2.minMaxLoc(scores)
            if score<.90 or not 0<px<scores.shape[1]-1 or not 0<py<scores.shape[0]-1:continue
            # Refine the correlation peak without changing the camera scale.
            def offset(before,center,after):
                divisor=before-2*center+after
                return float(np.clip(.5*(before-after)/divisor,-.5,.5)) if divisor<-.00001 else 0.
            dx=left+px+radius-x+offset(scores[py,px-1],score,scores[py,px+1])
            dy=top+py+radius-y+offset(scores[py-1,px],score,scores[py+1,px])
            scores[max(0,py-4):py+5,max(0,px-4):px+5]=-1
            if score-float(scores.max())<.10:continue
            cx,cy=int(round(x+dx)),int(round(y+dy))
            if not 0<=cx<w or not 0<=cy<h or not permitted[cy,cx]:continue
            matches.append((x,y,dx,dy,score))
        if len(matches)<3:return None
        matches=np.asarray(matches,dtype=np.float32)
        matches[:,:4]*=np.tile(screen_scale,2)
        shifts=matches[:,2:4]
        distances=np.linalg.norm(shifts[:,None]-shifts[None,:],axis=2)
        selected=distances[np.argmax((distances<1.5).sum(axis=1))]<1.5
        # The densest seed's neighbours can include one edge match more than
        # 1.5px from their median. Refine that consensus before validation;
        # one outlier must not discard dozens of agreeing map patches. Keep
        # the same residual, majority, spread and dense-agreement requirements.
        for _ in range(len(matches)):
            if not selected.any():return None
            centre=np.median(shifts[selected],axis=0)
            refined=selected&(np.linalg.norm(shifts-centre,axis=1)<1.5)
            if np.array_equal(refined,selected):break
            selected=refined
        if selected.sum()<3 or selected.sum()<len(matches)*.6:return None
        reference=matches[selected,:2]
        if np.ptp(reference[:,0])<200 or np.ptp(reference[:,1])<250:return None
        if cv2.contourArea(cv2.convexHull(reference))<10000:return None
        if selected.sum()<4:
            if matches[selected,4].min()<.93:return None
        shift=np.median(shifts[selected],axis=0)
        errors=np.linalg.norm(shifts[selected]-shift,axis=1)
        if np.median(errors)>.5 or errors.max()>1.5:return None
        # Seed optical tracking with map texture within each verified patch,
        # rather than treating a correlation centre as an optical corner.
        tracked_reference=[];tracked_current=[]
        for (x,y),(dx,dy) in zip(reference,shifts[selected]):
            x,y=np.rint(np.array([x,y])/screen_scale).astype(int)
            patch=background[y-radius:y+radius+1,x-radius:x+radius+1]
            corners=cv2.goodFeaturesToTrack(patch,20,.01,3)
            if corners is None:continue
            points=(corners.reshape(-1,2)+[x-radius,y-radius])*screen_scale
            tracked_reference.extend(points)
            tracked_current.extend(points+[dx,dy])
        if len(tracked_reference)<12:return None
        current=np.asarray(tracked_current,dtype=np.float32)
        mapped=np.asarray(tracked_reference,dtype=np.float32)@self.hint[:,:2].T+self.hint[:,2]
        matrix=self.hint.copy()
        matrix[:,2]-=matrix[:,:2]@shift
        # Correlation only proposes the shift. Verify the full mapped scenery,
        # including many independent high-contrast edges outside the patches.
        # Render the corrected map directly. Shifting the already cropped
        # projection introduces black strips and artificial edges, and a
        # second interpolation blurs precisely the edges used for validation.
        corrected=matrix*np.array([self.colour.shape[1]/self.world_size[0],
                                    self.colour.shape[0]/self.world_size[1]])[:,None]
        aligned=cv2.cvtColor(cv2.warpAffine(self.colour,corrected,
            (full_gray.shape[1],full_gray.shape[0]),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP),cv2.COLOR_RGB2GRAY)
        aligned=cv2.resize(aligned,(w,h),interpolation=cv2.INTER_AREA)
        difference=np.abs(aligned.astype(np.float32)-gray)
        edges=cv2.magnitude(cv2.Sobel(aligned,cv2.CV_32F,1,0),cv2.Sobel(aligned,cv2.CV_32F,0,1))>40
        visible=permitted>0
        edge_pixels=edges&visible
        sparse=(edge_pixels.sum()<1500)
        if sparse:
            # Flat arenas have fewer edges. Require six distributed matching
            # patches and stronger dense agreement. Score their final, directly
            # rendered alignment: the initial translation proposal can have a
            # different subpixel sampling phase despite correct map geometry.
            if edge_pixels.sum()<1000 or selected.sum()<6:return None
            correlations=[]
            for x,y in (reference+shift)/screen_scale:
                centre=(float(x),float(y))
                expected=cv2.getRectSubPix(aligned,(33,33),centre)
                observed=cv2.getRectSubPix(gray,(33,33),centre)
                correlations.append(float(cv2.matchTemplate(observed,expected,cv2.TM_CCOEFF_NORMED)[0,0]))
            if np.median(correlations)<.95:return None
        if np.mean(difference[edge_pixels]<20)<(.80 if sparse else .65):return None
        if np.mean(difference[visible]<25)<(.75 if sparse else .60):return None
        self.tracking=(full_gray,current,mapped)
        self.tracking_at=time.monotonic()
        self.hint=matrix.copy();self.hint_at=time.monotonic()
        return matrix,(len(reference),float(np.median(errors)))

    def track(self,gray,mask):
        """Track only map-verified scenery; reject drift and refresh absolute matches."""
        if self.tracking is None or time.monotonic()-self.tracking_at>2:
            return None
        old,source,target=self.tracking
        if old.shape!=gray.shape: return None
        points,status,error=cv2.calcOpticalFlowPyrLK(old,gray,source,None,
            winSize=(21,21),maxLevel=3)
        if points is None:return None
        back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,old,points,None,
            winSize=(21,21),maxLevel=3)
        if back is None:return None
        good=(status.ravel()>0)&(reverse.ravel()>0)&(error.ravel()<15)
        good&=np.linalg.norm(back-source,axis=1)<1
        xy=np.rint(points).astype(int)
        inside=(xy[:,0]>=0)&(xy[:,0]<gray.shape[1])&(xy[:,1]>=0)&(xy[:,1]<gray.shape[0])
        good&=inside
        good[inside]&=mask[xy[inside,1],xy[inside,0]]>0
        if np.count_nonzero(good)<18 or np.count_nonzero(good)<len(source)*.6:return None
        current=points[good];mapped=target[good]
        matrix,inliers=cv2.estimateAffinePartial2D(current,mapped,method=cv2.RANSAC,
            ransacReprojThreshold=3,maxIters=1000,confidence=.995)
        quality=valid_transform(current,mapped,matrix,inliers)
        if quality is None:return None
        selected=inliers.ravel().astype(bool)
        self.tracking=(gray,current[selected],mapped[selected])
        self.hint=matrix.copy();self.hint_at=time.monotonic()
        return matrix,quality

    def project(self,matrix,quality,size,method):
        if getattr(self,'current_cell',None) is not None:
            self.coordinate_reference=(np.asarray(self.current_cell).copy(),matrix.copy())
        walkable=project_walkable(self.grid,self.cell_size,self.world_size,matrix,size)
        background=None
        if self.colour is not None:
            colour_matrix=matrix*np.array([self.colour.shape[1]/self.world_size[0],
                                          self.colour.shape[0]/self.world_size[1]])[:,None]
            background=cv2.warpAffine(self.colour,colour_matrix,size,
                flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        points=self.tracking[1].copy() if self.tracking is not None else None
        return MapView(matrix,walkable,*quality,background,method,points)


def navigator_for_config(config):
    if config.get('avoidance_mode', 'Off') == 'Off':
        return None
    family=map_family(config.get('catalog_id',''))
    if family is None:
        return None
    from .config import assets
    return MapNavigator(assets()/'navigation'/f'{MAP_REFERENCES[family]}.npz')
