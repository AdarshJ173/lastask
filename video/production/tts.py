import sys, json, soundfile as sf
sys.path.insert(0, "/tmp/vid")
from script import LINES
from kokoro_onnx import Kokoro
k = Kokoro("/tmp/tts/kokoro-v1.0.onnx", "/tmp/tts/voices-v1.0.bin")
meta = []
for i, (sc, cap, sp) in enumerate(LINES):
    s, sr = k.create(sp, voice="af_heart", speed=1.0, lang="en-us")
    p = f"/tmp/vid/vo/{i:02d}.wav"; sf.write(p, s, sr)
    meta.append(dict(i=i, scene=sc, cap=cap, path=p, dur=len(s)/sr)); print(i, sc, round(len(s)/sr,2))
json.dump(meta, open("/tmp/vid/vo/meta.json","w"), indent=1)
print("total", round(sum(m["dur"] for m in meta),1))
