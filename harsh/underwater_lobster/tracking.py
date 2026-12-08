"""Small tracker adapter with optional supervision ByteTrack and deterministic fallback."""
class SimpleTrack:
    def __init__(self, track_id, box, score): self.track_id, self.box, self.score = track_id, box, score

class SimpleTracker:
    def __init__(self): self.next_id = 1
    def update(self, detections):
        return [SimpleTrack(self.next_id + i, d[:4], d[4]) for i,d in enumerate(detections)]
    def reset(self): self.next_id = 1

def make_tracker():
    try:
        from supervision import ByteTrack
        return ByteTrack()
    except ImportError:
        return SimpleTracker()
