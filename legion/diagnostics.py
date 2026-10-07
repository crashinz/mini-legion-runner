"""Bounded local fight evidence. Disk compression never delays movement input."""
import json
import queue
import threading
import time
from datetime import datetime


class FightDiagnostics:
    def __init__(self,root,boss,limit=120):
        self.folder=root/f'boss-{boss}'
        self.boss=boss
        self.run_id=datetime.now().isoformat(timespec='microseconds')
        self.limit=limit
        self.slot=0
        self.last_sample=-float('inf')
        self.pending=queue.Queue(maxsize=2)
        self.stopping=threading.Event()
        self.error=None
        self.worker=threading.Thread(target=self._write,daemon=True)
        self.worker.start()

    def offer(self,image,details):
        now=time.monotonic()
        event=bool(details.get('taps_sent') or details.get('drags_sent'))
        interval=.1 if details.get('state') in ('checking','candidate','blocked','holding') else .5
        if (now-self.last_sample<interval and not event) or self.error: return
        details=dict(details,boss=self.boss,run_id=self.run_id,time=datetime.now().isoformat(timespec='milliseconds'))
        try:
            # Runner images are not mutated after emission.
            self.pending.put_nowait((image,details))
            self.last_sample=now
        except queue.Full:
            if event:
                # Keep the newest actual input even when disk writing is busy.
                # Drop an older sample rather than blocking the combat loop.
                try:self.pending.get_nowait()
                except queue.Empty:pass
                try:
                    self.pending.put_nowait((image,details))
                    self.last_sample=now
                except queue.Full:pass

    def _write(self):
        try:
            self.folder.mkdir(parents=True,exist_ok=True)
            while not self.stopping.is_set() or not self.pending.empty():
                try: image,details=self.pending.get(timeout=.1)
                except queue.Empty: continue
                stem=self.folder/f'frame-{self.slot:03}'
                # Preserve exactly the recognition input for reproducible map fits.
                image.save(stem.with_suffix('.png'),compress_level=1)
                details['image_file']=stem.with_suffix('.png').name
                stem.with_suffix('.json').write_text(json.dumps(details,indent=2),encoding='utf8')
                self.slot=(self.slot+1)%self.limit
        except Exception as exc:
            self.error=str(exc)

    def close(self):
        self.stopping.set()
        self.worker.join(timeout=3)
