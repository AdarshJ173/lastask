import json, subprocess, numpy as np, soundfile as sf
meta=json.load(open("vo/meta.json")); order=["s1","s2","s3","s4","s5","s6","s7","s8"]
browser={"s1","s5","s7","s8"}
LABEL={"s1":"Project page","s2":"Live terminal · demo.py from the repo (illustrative weights)",
 "s3":"Live terminal · real repo code and tests","s4":"Live terminal · committed MovieLens 1M results",
 "s5":"Paper, Fig. 2","s6":"Live terminal · illustrative checks, real stopping rule",
 "s7":"Project page · pre-registered scorecard","s8":"github.com/AdarshJ173/lastask"}
SR=24000; audio=[]; ass=[]; t_glob=0.0; clips=[]
def ts(t): h=int(t//3600); m=int(t%3600//60); s=t%60; return f"{h}:{m:02d}:{s:05.2f}"
for sc in order:
    r=json.load(open(f"raw_{sc}.json")); dur=r["dur"]
    vf="setpts=PTS-STARTPTS"
    if sc in browser: vf+=",drawbox=x=1900:y=0:w=20:h=1080:color=0xFAF8F4:t=fill"
    out=f"clip_{sc}.mp4"
    subprocess.run(["ffmpeg","-loglevel","error","-y","-ss",f"{r['offset']:.3f}","-i",f"raw_{sc}.mp4","-t",f"{dur:.3f}",
      "-vf",vf,"-r","30","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",out],check=True)
    clips.append(out)
    buf=np.zeros(int(round(dur*SR)),np.float32)
    lines=[m for m in meta if m["scene"]==sc]
    for m,st in zip(lines,r["starts"]):
        s,sr=sf.read(m["path"],dtype="float32"); assert sr==SR
        i=int(st*SR); buf[i:i+len(s)]+=s[:len(buf)-i]
        ass.append(f"Dialogue: 0,{ts(t_glob+st)},{ts(t_glob+st+m['dur']+0.25)},Cap,,0,0,0,,{m['cap']}")
    ass.append(f"Dialogue: 1,{ts(t_glob)},{ts(t_glob+dur)},Lab,,0,0,0,,{LABEL[sc]}")
    audio.append(buf); t_glob+=dur
sf.write("vo_full.wav",np.concatenate(audio),SR)
open("list.txt","w").write("".join(f"file '{c}'\n" for c in clips))
head="""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Inter SemiBold,44,&H00FFFFFF,&H00FFFFFF,&H28161616,&H28161616,0,0,0,0,100,100,0,0,3,14,0,2,260,260,64,1
Style: Lab,Inter Medium,26,&H00FFFFFF,&H00FFFFFF,&H001E4CE8,&H001E4CE8,0,0,0,0,100,100,0,0,3,9,0,9,40,40,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
open("caps.ass","w").write(head+"\n".join(ass)+"\n")
print("total",round(t_glob,2))
