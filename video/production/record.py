"""Record each scene live from the Xvfb display, with actions timed to the voice-over."""
import json, subprocess, sys, time, os
os.environ["DISPLAY"] = ":99"
LEAD, GAP, TAIL = 0.6, 0.35, 0.7
meta = json.load(open("/tmp/vid/vo/meta.json"))
scenes = {}
for m in meta: scenes.setdefault(m["scene"], []).append(m)

def plan(name):
    t, starts = LEAD, []
    for m in scenes[name]:
        starts.append(t); t += m["dur"] + GAP
    return starts, t - GAP + TAIL

def sh(cmd): subprocess.run(cmd, shell=True)
def xd(*a): subprocess.run(["xdotool", *a])
def typ(s, d=55): xd("type", "--delay", str(d), s)
def enter(): xd("key", "Return")
def wheel(n, btn="5", gap=0.07):
    for _ in range(n): xd("click", btn); time.sleep(gap)

def term_ready():
    sh("/tmp/start_term.sh >/dev/null"); time.sleep(0.5)
def term_clear():
    w = subprocess.run(["xdotool","search","--name","^rec$"],capture_output=True,text=True).stdout.split()[0]
    xd("windowactivate","--sync",w); xd("mousemove","1919","1079")
    typ("clear", 10); enter(); time.sleep(0.8)

# scene -> (prep, [(time_fn(starts), action)])
S = {
 "s1": (lambda: sh("/tmp/vid/browser.sh http://127.0.0.1:8077/ 2 0"),
        [(lambda T: T[1]-0.3, lambda: wheel(14, gap=0.09))]),
 "s2": (lambda: (term_ready(), term_clear()),
        [(lambda T: 0.15, lambda: (typ("python demo.py"), enter())),
         (lambda T: T[1]+2.0, lambda: (typ("y", 1), enter())),
         (lambda T: T[1]+4.2, lambda: (typ("y", 1), enter()))]),
 "s3": (term_clear,
        [(lambda T: 0.15, lambda: (typ("cat video/plug_in.py"), enter())),
         (lambda T: T[1]-1.5, lambda: (typ("python video/plug_in.py", 45), enter())),
         (lambda T: T[2]-0.4, lambda: (typ("python -m unittest -v test_lastask", 40), enter()))]),
 "s4": (term_clear,
        [(lambda T: 0.15, lambda: (typ("python video/results_1m.py"), enter()))]),
 "s5": (lambda: sh("/tmp/vid/browser.sh 'http://127.0.0.1:8077/paper/#fig-lastask' 4 -2"), []),
 "s6": (lambda: (term_ready(), term_clear()),
        [(lambda T: T[0]+3.6, lambda: (typ("python video/verify_budget.py", 45), enter()))]),
 "s7": (lambda: sh("/tmp/vid/browser.sh 'http://127.0.0.1:8077/#scorecard' 2 -3"), []),
 "s8": (lambda: sh("/tmp/vid/browser.sh 'http://127.0.0.1:8077/#reproduce' 2 -3"), []),
}

def record(name):
    prep, acts = S[name]
    starts, dur = plan(name)
    prep(); time.sleep(0.5)
    out = f"/tmp/vid/raw_{name}.mp4"
    t_launch = time.time()
    p = subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","x11grab","-draw_mouse","0","-framerate","30",
        "-video_size","1920x1080","-i",":99","-t",str(dur+2.0),"-c:v","libx264","-preset","ultrafast","-crf","12",out])
    time.sleep(1.0)
    t0 = time.time()
    todo = sorted(((f(starts), a) for f, a in acts), key=lambda x: x[0])
    for at, a in todo:
        while time.time() - t0 < at: time.sleep(0.01)
        a()
    p.wait()
    json.dump(dict(offset=t0-t_launch+0.12, dur=dur, starts=starts), open(f"/tmp/vid/raw_{name}.json","w"))
    print(name, round(dur,2), "offset", round(t0-t_launch,2), flush=True)

for n in (sys.argv[1:] or list(S)): record(n)
