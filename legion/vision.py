from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image

WIDTH = 780


def normalized(image):
    prepared=getattr(image,'_legion_normalized_frame',None)
    if prepared is not None:return prepared
    if image.width == WIDTH:
        return image
    return image.resize((WIDTH, round(image.height * WIDTH / image.width)), Image.Resampling.LANCZOS)


def prepare_video_frame(image):
    """Prepare a newly decoded, read-only frame once before publishing it.

    Recognition workers share captured pixels without mutating them. Ordinary
    screenshots and editable caller images are not cached by normalized().
    """
    if image.width!=WIDTH:image._legion_normalized_frame=normalized(image)
    return image


def pixel_box(box, image):
    return tuple(round(v * (image.width if i % 2 == 0 else image.height)) for i, v in enumerate(box))


@dataclass(frozen=True)
class Hit:
    x: float
    y: float
    score: float
    width: int
    height: int


def matches(image, template, box=(0, 0, 1, 1), threshold=.84, scales=(.9, 1, 1.1)):
    """Find full template instances; suppress overlapping scale duplicates."""
    left, top, right, bottom = pixel_box(box, image)
    source = np.array(image.crop((left, top, right, bottom)).convert("RGB"))
    found = []
    for scale in scales:
        w, h = round(template.width * scale), round(template.height * scale)
        if min(w, h) < 3 or w > source.shape[1] or h > source.shape[0]:
            continue
        target = np.array(template.resize((w, h)).convert("RGB"))
        if target.std() < 3:
            continue
        scores = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED)
        for _ in range(80):
            _, score, _, point = cv2.minMaxLoc(scores)
            if score < threshold:
                break
            x, y = point
            # Correlation alone also matches a darkened button behind a modal.
            # Reject substantially dimmed samples before they can become click targets.
            brightness=source[y:y+h,x:x+w].mean()/max(1,target.mean())
            if .70 <= brightness <= 1.8:
                found.append(Hit(left + x + w / 2, top + y + h / 2, score, w, h))
            scores[max(0, y-h//2):y+h//2+1, max(0, x-w//2):x+w//2+1] = -1
    result = []
    for hit in sorted(found, key=lambda item: -item.score):
        if all(abs(hit.x - old.x) > max(hit.width, old.width)/2 or
               abs(hit.y - old.y) > max(hit.height, old.height)/2 for old in result):
            result.append(hit)
    return sorted(result, key=lambda item: item.y)


def first_target(image, go, skull, panel, threshold=.84):
    """First visible live row. Require every preceding full status row to be dead."""
    live = matches(image, go, panel, threshold)
    dead = matches(image, skull, panel, threshold)
    if not live:
        return None, dead
    target = live[0]
    # Multiple 'Go' rows are okay: choose the topmost, never an arbitrary match.
    return target, dead


class TemplateLocator:
    """Search a fixed HUD control near its last location, verifying fresh pixels.

    A missed local match always falls back to the original search region. The
    remembered location is never itself evidence that a control is still there.
    """
    def __init__(self,template,box,threshold,scales=(.95,1,1.05)):
        self.template,self.box,self.threshold,self.scales=template,box,threshold,scales
        self.hint=None
        self.size=None

    def locate(self,image):
        if self.hint is not None and self.size==image.size:
            hit=self.hint;w,h=image.size
            box=(max(self.box[0],(hit.x-hit.width/2-6)/w),
                 max(self.box[1],(hit.y-hit.height/2-6)/h),
                 min(self.box[2],(hit.x+hit.width/2+6)/w),
                 min(self.box[3],(hit.y+hit.height/2+6)/h))
            found=matches(image,self.template,box,self.threshold,self.scales)
            if found:
                self.hint=max(found,key=lambda row:row.score)
                return self.hint
        found=matches(image,self.template,self.box,self.threshold,self.scales)
        self.hint=max(found,key=lambda row:row.score) if found else None
        self.size=image.size
        return self.hint
